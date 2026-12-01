/* Host runtime for the firmware-in-the-loop harness: implements the ESP-IDF and esp-modbus calls the
 * unmodified firmware sources make. It plays three parts, none of them firmware:
 *   - the RS-485 bus (a rogue or man-in-the-middle slave: it returns whatever frame the harness sets),
 *   - the ADS1115 (an ideal converter: it turns the voltage the harness sets into a 16-bit code),
 *   - the MQTT connection (it records what the firmware hands to esp_mqtt_client_publish).
 */
#include "host_stubs.h"
#include <math.h>

/* ---------- log capture ---------- */
static char g_log[8192];
static int g_log_len;
void host_log(int level, const char *tag, const char *fmt, ...)
{
    if (level > 2) return;
    char tmp[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    int n = snprintf(g_log + g_log_len, sizeof g_log - g_log_len, "%c [%s] %s\n", level == 1 ? 'E' : 'W', tag, tmp);
    if (n > 0 && g_log_len + n < (int)sizeof g_log) g_log_len += n;
}
const char *host_log_capture(void) { return g_log; }

const char *esp_err_to_name(esp_err_t e)
{
    switch (e) {
    case ESP_OK: return "ESP_OK";
    case ESP_FAIL: return "ESP_FAIL";
    case ESP_ERR_INVALID_ARG: return "ESP_ERR_INVALID_ARG";
    case ESP_ERR_INVALID_STATE: return "ESP_ERR_INVALID_STATE";
    case ESP_ERR_TIMEOUT: return "ESP_ERR_TIMEOUT";
    case ESP_ERR_INVALID_RESPONSE: return "ESP_ERR_INVALID_RESPONSE";
    default: return "ESP_ERR_OTHER";
    }
}

/* ---------- virtual time ---------- */
static int64_t g_now_us;
int64_t esp_timer_get_time(void) { return g_now_us; }
void vTaskDelay(TickType_t t) { g_now_us += (int64_t)t * portTICK_PERIOD_MS * 1000; }
void sys_delay_ms(uint32_t ms) { g_now_us += (int64_t)ms * 1000; }
void esp_restart(void) { host_log(1, "host", "esp_restart called"); }

/* ---------- RS-485 bus ---------- */
static uint8_t g_reply[256];
static int g_reply_len;
static uint8_t g_rx[256];
static int g_rx_len, g_rx_pos;
int host_last_tx_len;
uint8_t host_last_tx[32];

void host_bus_set_reply(const uint8_t *b, int n)
{
    g_reply_len = n > (int)sizeof g_reply ? (int)sizeof g_reply : n;
    if (g_reply_len > 0) memcpy(g_reply, b, g_reply_len);
}
int uart_write_bytes(uart_port_t p, const void *src, size_t n)
{
    (void)p;
    host_last_tx_len = n > sizeof host_last_tx ? (int)sizeof host_last_tx : (int)n;
    memcpy(host_last_tx, src, host_last_tx_len);
    const uint8_t *b = (const uint8_t *)src;
    if (n == 8 && b[1] == 0x03) { /* a read request: the bus answers with the harness frame */
        memcpy(g_rx, g_reply, g_reply_len);
        g_rx_len = g_reply_len;
        g_rx_pos = 0;
    }
    return (int)n;
}
int uart_read_bytes(uart_port_t p, void *buf, uint32_t len, TickType_t wait)
{
    (void)p; (void)wait;
    int avail = g_rx_len - g_rx_pos;
    int n = avail < (int)len ? avail : (int)len;
    if (n > 0) { memcpy(buf, g_rx + g_rx_pos, n); g_rx_pos += n; }
    return n;
}
esp_err_t uart_flush_input(uart_port_t p) { (void)p; g_rx_len = g_rx_pos = 0; return ESP_OK; }
esp_err_t uart_wait_tx_done(uart_port_t p, TickType_t t) { (void)p; (void)t; return ESP_OK; }
esp_err_t uart_driver_install(uart_port_t p, int rx, int tx, int q, void *qh, int f) { (void)p;(void)rx;(void)tx;(void)q;(void)qh;(void)f; return ESP_OK; }
esp_err_t uart_driver_delete(uart_port_t p) { (void)p; return ESP_OK; }
esp_err_t uart_param_config(uart_port_t p, const uart_config_t *c) { (void)p; (void)c; return ESP_OK; }
esp_err_t uart_set_pin(uart_port_t p, int a, int b, int c, int d) { (void)p;(void)a;(void)b;(void)c;(void)d; return ESP_OK; }
esp_err_t uart_set_mode(uart_port_t p, int m) { (void)p; (void)m; return ESP_OK; }

/* esp-modbus master boundary. The real stack is not compiled. This stand-in applies the frame test that
 * the library's receive path applies (length and CRC over the whole frame: mbrtu_m.c:176-178 in
 * esp-modbus 1.0.15; unit address and byte count as in the function-0x03 handler), then copies the
 * register words, high byte first, into the caller's buffer. */
static uint16_t crc16(const uint8_t *d, int n)
{
    uint16_t c = 0xFFFF;
    for (int i = 0; i < n; i++) {
        c ^= d[i];
        for (int k = 0; k < 8; k++) c = (c & 1) ? (uint16_t)((c >> 1) ^ 0xA001) : (uint16_t)(c >> 1);
    }
    return c;
}
esp_err_t mbc_master_init(int port, void **h) { (void)port; static int dummy; *h = &dummy; return ESP_OK; }
esp_err_t mbc_master_setup(void *comm) { (void)comm; return ESP_OK; }
esp_err_t mbc_master_start(void) { return ESP_OK; }
esp_err_t mbc_master_destroy(void) { return ESP_OK; }
esp_err_t mbc_master_send_request(mb_param_request_t *req, void *data)
{
    int want = 5 + 2 * req->reg_size;
    if (g_reply_len == 0) return ESP_ERR_TIMEOUT;
    if (g_reply_len != want || crc16(g_reply, g_reply_len) != 0 || g_reply[0] != req->slave_addr ||
        g_reply[1] != 0x03 || g_reply[2] != 2 * req->reg_size)
        return ESP_ERR_INVALID_RESPONSE;
    uint16_t *out = (uint16_t *)data;
    for (int i = 0; i < req->reg_size; i++) out[i] = (uint16_t)((g_reply[3 + 2 * i] << 8) | g_reply[4 + 2 * i]);
    return ESP_OK;
}

/* ---------- I2C and ADS1115 ---------- */
typedef struct { uint8_t w[8]; int nw; uint8_t *rd; size_t nrd; } i2c_cmd_t;
static double g_volts;
static uint16_t g_cfg[128];
uint16_t host_last_ads_config;
void host_adc_set_volts(double v) { g_volts = v; }
esp_err_t i2c_param_config(i2c_port_t p, const i2c_config_t *c) { (void)p; (void)c; return ESP_OK; }
esp_err_t i2c_driver_install(i2c_port_t p, int m, size_t r, size_t t, int f) { (void)p;(void)m;(void)r;(void)t;(void)f; return ESP_OK; }
i2c_cmd_handle_t i2c_cmd_link_create(void) { return calloc(1, sizeof(i2c_cmd_t)); }
void i2c_cmd_link_delete(i2c_cmd_handle_t h) { free(h); }
esp_err_t i2c_master_start(i2c_cmd_handle_t h) { (void)h; return ESP_OK; }
esp_err_t i2c_master_stop(i2c_cmd_handle_t h) { (void)h; return ESP_OK; }
esp_err_t i2c_master_write_byte(i2c_cmd_handle_t h, uint8_t b, bool a) { i2c_cmd_t *c = h; (void)a; if (c->nw < 8) c->w[c->nw++] = b; return ESP_OK; }
esp_err_t i2c_master_write(i2c_cmd_handle_t h, const uint8_t *d, size_t n, bool a) { i2c_cmd_t *c = h; (void)a; for (size_t i = 0; i < n; i++) if (c->nw < 8) c->w[c->nw++] = d[i]; return ESP_OK; }
esp_err_t i2c_master_read(i2c_cmd_handle_t h, uint8_t *d, size_t n, int a) { i2c_cmd_t *c = h; (void)a; c->rd = d; c->nrd = n; return ESP_OK; }
esp_err_t i2c_master_cmd_begin(i2c_port_t p, i2c_cmd_handle_t h, TickType_t t)
{
    (void)p; (void)t;
    i2c_cmd_t *c = h;
    int addr = c->w[0] >> 1;
    if (c->rd == NULL) { /* a register write: addr byte, reg, hi, lo */
        if (c->w[1] == 0x01) { g_cfg[addr] = (uint16_t)((c->w[2] << 8) | c->w[3]); host_last_ads_config = g_cfg[addr]; }
        return ESP_OK;
    }
    uint16_t val = 0;
    if (c->w[1] == 0x00) { /* conversion register: ideal converter at the programmed full-scale range */
        static const double fsr[8] = {6.144, 4.096, 2.048, 1.024, 0.512, 0.256, 0.256, 0.256};
        double f = fsr[(g_cfg[addr] >> 9) & 7];
        double code = floor(g_volts / f * 32768.0 + 0.5);
        if (code > 32767) code = 32767;
        if (code < -32768) code = -32768;
        val = (uint16_t)(int16_t)code;
    } else if (c->w[1] == 0x01) val = g_cfg[addr];
    c->rd[0] = (uint8_t)(val >> 8);
    c->rd[1] = (uint8_t)(val & 0xFF);
    return ESP_OK;
}

/* ---------- MQTT ---------- */
int ERR; /* defined in main.c in the firmware */
void Red_on(void) {}
static int g_pub_count, g_pub_qos, g_pub_retain, g_pub_len;
static char g_pub_topic[128], g_pub_data[4096];
void host_reset_cycle(void) { g_log_len = 0; g_log[0] = 0; g_pub_count = 0; g_pub_len = 0; g_pub_data[0] = 0; g_pub_topic[0] = 0; }
int esp_mqtt_client_publish(esp_mqtt_client_handle_t c, const char *topic, const char *data, int len, int qos, int retain)
{
    (void)c;
    snprintf(g_pub_topic, sizeof g_pub_topic, "%s", topic);
    if (len > (int)sizeof g_pub_data - 1) len = (int)sizeof g_pub_data - 1;
    memcpy(g_pub_data, data, len);
    g_pub_data[len] = 0;
    g_pub_len = len; g_pub_qos = qos; g_pub_retain = retain;
    return ++g_pub_count;
}
esp_mqtt_client_handle_t esp_mqtt_client_init(const esp_mqtt_client_config_t *c) { (void)c; return (void *)1; }
esp_err_t esp_mqtt_client_register_event(esp_mqtt_client_handle_t c, int id, void *h, void *a) { (void)c;(void)id;(void)h;(void)a; return ESP_OK; }
esp_err_t esp_mqtt_client_start(esp_mqtt_client_handle_t c) { (void)c; return ESP_OK; }
int esp_mqtt_client_subscribe_single(esp_mqtt_client_handle_t c, const char *t, int q) { (void)c;(void)t;(void)q; return 1; }
int esp_mqtt_client_unsubscribe(esp_mqtt_client_handle_t c, const char *t) { (void)c;(void)t; return 1; }
int host_pub_count(void) { return g_pub_count; }
const char *host_pub_topic(void) { return g_pub_topic; }
const char *host_pub_data(void) { return g_pub_data; }
int host_pub_qos(void) { return g_pub_qos; }
int host_pub_retain(void) { return g_pub_retain; }
int host_pub_len(void) { return g_pub_len; }
