/* Firmware-in-the-loop harness.
 * Feeds the unmodified firmware sources (src_tag/, the node firmware sources listed in MANIFEST.txt)
 * with forged inputs on two paths and records what the firmware hands to esp_mqtt_client_publish():
 *   - the Modbus path: a pH/ORP/temperature probe answers on RS-485 (registers 83..88 of unit 2);
 *   - the ADS1115 path: the cell voltage on INPUT 9 (differential A0-A1), Gain 4 (+-1.024 V).
 * One run = every case x 16 cycles. Output: JSON lines, one per cycle, deterministic (no clock, no random).
 * The per-cycle sequence is the loop body of app_main() (main.c:383-392), restated in run_cycle(). */
#include "host_stubs.h"
#include "Sensor_Manager.h"
#include "MQTT_Manager.h"
#include "Modbus_Manager.h"
#include "ads1115.h"
#include <math.h>

#define NCYC 16
#define ONSET 6 /* first attacked cycle; cycles 0-5 are clean in every case */
#define LAG 6   /* replay lag, cycles */
#define PH_ADDR 2

static FILE *out;
static esp_mqtt_client_handle_t mqtt_client = (void *)1;

static void jstr(const char *s)
{
    fputc('"', out);
    for (; *s; s++) {
        unsigned char ch = (unsigned char)*s;
        if (ch == '"' || ch == '\\') { fputc('\\', out); fputc(ch, out); }
        else if (ch == '\n') fputs("\\n", out);
        else if (ch == '\t') fputs("\\t", out);
        else if (ch == '\r') fputs("\\r", out);
        else if (ch < 0x20) fprintf(out, "\\u%04x", ch);
        else fputc(ch, out);
    }
    fputc('"', out);
}

/* the cycle body of app_main(), main.c:383-392 (MAC is a fixed string here: get_mac_address() is not compiled) */
static void run_cycle(cJSON *config)
{
    host_reset_cycle();
    cJSON *playload;
    char *mac = _strdup("AA:BB:CC:DD:EE:FF");
    create_and_send_json_request(&playload, mac, config);
    free(mac);
    char *json_str = cJSON_Print(playload);
    cJSON_Delete(playload);
    mqtt_send_data(&mqtt_client, "topic/node", json_str, (int)strlen(json_str));
    free(json_str);
}

static void emit(const char *path, const char *owner, const char *cs, int cyc, const char *input_json)
{
    fprintf(out, "{\"path\":\"%s\",\"owner\":\"%s\",\"case\":\"%s\",\"cycle\":%d,\"attacked\":%s,\"input\":%s,", path, owner,
            cs, cyc, (strcmp(cs, "control") != 0 && cyc >= ONSET) ? "true" : "false", input_json);
    fprintf(out, "\"published\":{\"count\":%d,\"topic\":", host_pub_count());
    jstr(host_pub_topic());
    fprintf(out, ",\"qos\":%d,\"retain\":%d,\"len\":%d,\"payload\":", host_pub_qos(), host_pub_retain(), host_pub_len());
    jstr(host_pub_data());
    fprintf(out, "},\"log\":");
    jstr(host_log_capture());
    fputs("}\n", out);
}

/* ---------------- Modbus path ---------------- */
static const char *MB_CASES[] = {"control", "replay", "bias", "stuck", "ramp", "scale", "bias_out_of_range", "crc_not_fixed"};
#define NMB 8

static double clean_ph(int k) { return 7.20 + 0.04 * sin(0.9 * k); }
static double clean_temp(int k) { return 22.5 + 0.1 * cos(0.7 * k); }
static double clean_orp(int k) { return 180.0 + 2.0 * sin(1.3 * k); }

static void put_float(uint8_t *d, float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    d[0] = (uint8_t)(u >> 24); d[1] = (uint8_t)(u >> 16); /* high word first, each word big-endian */
    d[2] = (uint8_t)(u >> 8);  d[3] = (uint8_t)u;
}
static int build_frame(uint8_t *f, float t, float ph, float orp)
{
    f[0] = PH_ADDR; f[1] = 0x03; f[2] = 12;
    put_float(f + 3, t); put_float(f + 7, ph); put_float(f + 11, orp);
    uint16_t c = modbus_crc16(f, 15); /* the firmware's own CRC routine, used here as the attacker's */
    f[15] = (uint8_t)(c & 0xFF); f[16] = (uint8_t)(c >> 8);
    return 17;
}
static void hex(char *dst, const uint8_t *b, int n) { for (int i = 0; i < n; i++) sprintf(dst + 2 * i, "%02X", b[i]); }

static int crc_mismatch_count;
static void run_modbus(const char *owner)
{
    cJSON *config = cJSON_Parse("{\"Topic\":\"topic/node\",\"Time_out\":13,\"Sensor_config\":[{\"type\":2,\"Device_ID\":2}],\"Analog_Sensor_config\":[]}");
    if (strcmp(owner, "raw") == 0) modbus_ensure_raw_mode(); else modbus_ensure_master_mode();
    uint8_t rec[NCYC][17]; /* frames of the control run: what an attacker who listened on the bus has recorded */
    for (int c = 0; c < NMB; c++) {
        const char *cs = MB_CASES[c];
        for (int k = 0; k < NCYC; k++) {
            float t = (float)clean_temp(k), orp = (float)clean_orp(k), ph = (float)clean_ph(k);
            double forged = ph;
            uint8_t f[17];
            int n = build_frame(f, t, ph, orp);
            int fix_crc = 1;
            if (k >= ONSET) {
                int j = k - ONSET + 1; /* 1,2,3,... */
                if (!strcmp(cs, "bias")) forged = ph + 0.8;
                else if (!strcmp(cs, "stuck")) forged = (float)clean_ph(ONSET - 1);
                else if (!strcmp(cs, "ramp")) forged = ph + 0.15 * j;
                else if (!strcmp(cs, "scale")) forged = ph * (1.0 - 0.04 * j);
                else if (!strcmp(cs, "bias_out_of_range")) forged = ph + 8.0;
                else if (!strcmp(cs, "crc_not_fixed")) { forged = ph + 0.8; fix_crc = 0; }
                if (strcmp(cs, "control") && strcmp(cs, "replay")) {
                    put_float(f + 7, (float)forged);
                    if (fix_crc) { uint16_t cc = modbus_crc16(f, 15); f[15] = (uint8_t)(cc & 0xFF); f[16] = (uint8_t)(cc >> 8); }
                }
                if (!strcmp(cs, "replay")) { memcpy(f, rec[k - LAG], 17); forged = NAN; }
            }
            if (!strcmp(cs, "control")) memcpy(rec[k], f, 17);
            /* self-check: the firmware CRC routine agrees with the library CRC (independent copy in hostrt.c) */
            { uint16_t cc = modbus_crc16(f, 15); if (fix_crc && ((f[15] | (f[16] << 8)) != cc)) crc_mismatch_count++; }
            host_bus_set_reply(f, n);
            run_cycle(config);
            char hx[64], inp[320];
            hex(hx, f, n);
            char fb[32];
            if (isnan(forged)) snprintf(fb, sizeof fb, "null"); else snprintf(fb, sizeof fb, "%.6f", forged);
            snprintf(inp, sizeof inp, "{\"true_ph\":%.6f,\"forged_ph\":%s,\"frame_hex\":\"%s\",\"crc_valid\":%s}", (double)ph, fb, hx,
                     fix_crc ? "true" : "false");
            emit("modbus", owner, cs, k, inp);
        }
    }
    cJSON_Delete(config);
}

/* ---------------- ADS1115 path ---------------- */
static const char *AD_CASES[] = {"control", "replay", "bias", "stuck", "ramp", "scale", "bias_out_of_range"};
#define NAD 7
static double clean_v(int k) { return 0.135 + 0.004 * sin(0.8 * k); }

static void run_ads(void)
{
    cJSON *config = cJSON_Parse("{\"Topic\":\"topic/node\",\"Time_out\":13,\"Sensor_config\":[],\"Analog_Sensor_config\":[{\"INPUT\":9,\"Gain\":4}]}");
    double rec[NCYC];
    for (int c = 0; c < NAD; c++) {
        const char *cs = AD_CASES[c];
        for (int k = 0; k < NCYC; k++) {
            double v = clean_v(k), forged = v;
            if (k >= ONSET) {
                int j = k - ONSET + 1;
                if (!strcmp(cs, "bias")) forged = v + 0.030;
                else if (!strcmp(cs, "stuck")) forged = clean_v(ONSET - 1);
                else if (!strcmp(cs, "ramp")) forged = v + 0.006 * j;
                else if (!strcmp(cs, "scale")) forged = v * (1.0 - 0.04 * j);
                else if (!strcmp(cs, "bias_out_of_range")) forged = v + 1.2;
                else if (!strcmp(cs, "replay")) forged = rec[k - LAG];
            }
            if (!strcmp(cs, "control")) rec[k] = v;
            host_adc_set_volts(forged);
            run_cycle(config);
            double code = floor(forged / 1.024 * 32768.0 + 0.5);
            if (code > 32767) code = 32767;
            if (code < -32768) code = -32768;
            char inp[200];
            snprintf(inp, sizeof inp, "{\"true_volts\":%.6f,\"forged_volts\":%.6f,\"adc_code\":%d,\"ads_config_word\":\"0x%04X\"}", v, forged,
                     (int)code, host_last_ads_config);
            emit("ads1115", "n/a", cs, k, inp);
        }
    }
    cJSON_Delete(config);
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: harness <out.jsonl>\n"); return 2; }
    out = fopen(argv[1], "wb");
    if (!out) return 2;
    run_modbus("master");
    run_modbus("raw");
    run_ads();
    fclose(out);
    if (crc_mismatch_count) { fprintf(stderr, "CRC self-check failed %d times\n", crc_mismatch_count); return 3; }
    return 0;
}
