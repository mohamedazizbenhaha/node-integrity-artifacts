/* Host-build shim for the ESP-IDF headers the firmware sources include.
 * Nothing here is firmware; it only lets the unmodified firmware .c files compile on a PC.
 * The control API at the bottom is used by harness.c to play the part of the RS-485 bus,
 * the ADS1115 and the MQTT broker connection. */
#pragma once
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#define __attribute__(x)

typedef int esp_err_t;
#define ESP_OK 0
#define ESP_FAIL -1
#define ESP_ERR_INVALID_ARG 0x102
#define ESP_ERR_INVALID_STATE 0x103
#define ESP_ERR_TIMEOUT 0x107
#define ESP_ERR_INVALID_RESPONSE 0x108
const char *esp_err_to_name(esp_err_t e);
#define ESP_ERROR_CHECK(x) (void)(x)
#define MB_RETURN_ON_FALSE(a, err_code, tag, fmt, ...) \
    do { if (!(a)) { return err_code; } } while (0)

/* logging: every ESP_LOGx line goes to host_log(); the harness keeps levels E and W per cycle */
typedef int esp_log_level_t;
enum { ESP_LOG_NONE, ESP_LOG_ERROR, ESP_LOG_WARN, ESP_LOG_INFO, ESP_LOG_DEBUG, ESP_LOG_VERBOSE };
void host_log(int level, const char *tag, const char *fmt, ...);
#define ESP_LOGE(tag, ...) host_log(1, tag, __VA_ARGS__)
#define ESP_LOGW(tag, ...) host_log(2, tag, __VA_ARGS__)
#define ESP_LOGI(tag, ...) host_log(3, tag, __VA_ARGS__)
#define ESP_LOGD(tag, ...) host_log(4, tag, __VA_ARGS__)
#define ESP_LOGV(tag, ...) host_log(5, tag, __VA_ARGS__)
#define ESP_LOG_BUFFER_HEX_LEVEL(...) ((void)0)

/* time and RTOS: a virtual clock, no real waiting */
int64_t esp_timer_get_time(void);
typedef uint32_t TickType_t;
typedef int BaseType_t;
#define portTICK_PERIOD_MS 10 /* CONFIG_FREERTOS_HZ = 100 in sdkconfig */
#define pdMS_TO_TICKS(ms) ((TickType_t)(((uint64_t)(ms)) / portTICK_PERIOD_MS))
#define pdTRUE 1
#define pdFALSE 0
void vTaskDelay(TickType_t t);
void sys_delay_ms(uint32_t ms);
void esp_restart(void);

/* gpio / uart */
typedef int gpio_num_t;
#define GPIO_NUM_4 4
#define GPIO_NUM_16 16
#define GPIO_NUM_17 17
#define GPIO_PULLUP_ENABLE 1
typedef int uart_port_t;
#define UART_NUM_2 2
#define UART_PIN_NO_CHANGE (-1)
#define UART_MODE_RS485_HALF_DUPLEX 3
#define UART_DATA_8_BITS 3
#define UART_PARITY_DISABLE 0
#define UART_STOP_BITS_1 1
#define UART_HW_FLOWCTRL_DISABLE 0
#define UART_SCLK_DEFAULT 0
typedef struct {
    int baud_rate, data_bits, parity, stop_bits, flow_ctrl, rx_flow_ctrl_thresh, source_clk;
} uart_config_t;
int uart_write_bytes(uart_port_t p, const void *src, size_t n);
int uart_read_bytes(uart_port_t p, void *buf, uint32_t len, TickType_t wait);
esp_err_t uart_flush_input(uart_port_t p);
esp_err_t uart_wait_tx_done(uart_port_t p, TickType_t t);
esp_err_t uart_driver_install(uart_port_t p, int rx, int tx, int q, void *qh, int flags);
esp_err_t uart_driver_delete(uart_port_t p);
esp_err_t uart_param_config(uart_port_t p, const uart_config_t *c);
esp_err_t uart_set_pin(uart_port_t p, int tx, int rx, int rts, int cts);
esp_err_t uart_set_mode(uart_port_t p, int mode);

/* i2c (legacy command-link API used by ads1115.c) */
typedef int i2c_port_t;
#define I2C_NUM_1 1
#define I2C_MODE_MASTER 1
#define I2C_MASTER_WRITE 0
#define I2C_MASTER_READ 1
#define I2C_MASTER_LAST_NACK 2
typedef struct { int mode, sda_io_num, sda_pullup_en, scl_io_num, scl_pullup_en;
                 struct { uint32_t clk_speed; } master; } i2c_config_t;
typedef void *i2c_cmd_handle_t;
esp_err_t i2c_param_config(i2c_port_t p, const i2c_config_t *c);
esp_err_t i2c_driver_install(i2c_port_t p, int mode, size_t rx, size_t tx, int flags);
i2c_cmd_handle_t i2c_cmd_link_create(void);
void i2c_cmd_link_delete(i2c_cmd_handle_t h);
esp_err_t i2c_master_start(i2c_cmd_handle_t h);
esp_err_t i2c_master_stop(i2c_cmd_handle_t h);
esp_err_t i2c_master_write_byte(i2c_cmd_handle_t h, uint8_t b, bool ack);
esp_err_t i2c_master_write(i2c_cmd_handle_t h, const uint8_t *d, size_t n, bool ack);
esp_err_t i2c_master_read(i2c_cmd_handle_t h, uint8_t *d, size_t n, int ack);
esp_err_t i2c_master_cmd_begin(i2c_port_t p, i2c_cmd_handle_t h, TickType_t t);

/* esp-modbus master stack boundary */
typedef struct { uint8_t slave_addr; uint8_t command; uint16_t reg_start; uint16_t reg_size; } mb_param_request_t;
typedef struct { int port, mode, baudrate, parity; } mb_communication_info_t;
#define MB_PORT_SERIAL_MASTER 0
enum { MB_MODE_RTU = 0 };
enum { MB_PARITY_NONE = 0 };
esp_err_t mbc_master_init(int port, void **h);
esp_err_t mbc_master_setup(void *comm);
esp_err_t mbc_master_start(void);
esp_err_t mbc_master_destroy(void);
esp_err_t mbc_master_send_request(mb_param_request_t *req, void *data);

/* mqtt client boundary */
typedef void *esp_mqtt_client_handle_t;
typedef const char *esp_event_base_t;
typedef struct { struct { struct { const char *uri; } address; } broker;
                 struct { const char *username; struct { const char *password; } authentication; } credentials; } esp_mqtt_client_config_t;
int esp_mqtt_client_publish(esp_mqtt_client_handle_t c, const char *topic, const char *data, int len, int qos, int retain);
esp_mqtt_client_handle_t esp_mqtt_client_init(const esp_mqtt_client_config_t *c);
esp_err_t esp_mqtt_client_register_event(esp_mqtt_client_handle_t c, int id, void *h, void *args);
esp_err_t esp_mqtt_client_start(esp_mqtt_client_handle_t c);
int esp_mqtt_client_subscribe_single(esp_mqtt_client_handle_t c, const char *t, int qos);
int esp_mqtt_client_unsubscribe(esp_mqtt_client_handle_t c, const char *t);
#define ESP_EVENT_ANY_ID (-1)
typedef int esp_mqtt_event_id_t;
enum { MQTT_EVENT_CONNECTED = 1, MQTT_EVENT_DISCONNECTED, MQTT_EVENT_SUBSCRIBED, MQTT_EVENT_UNSUBSCRIBED,
       MQTT_EVENT_PUBLISHED, MQTT_EVENT_DATA, MQTT_EVENT_ERROR };
typedef struct esp_mqtt_event_t { int event_id, msg_id, topic_len, data_len; const char *topic, *data;
    struct { int error_type, connect_return_code, esp_transport_sock_errno; } *error_handle; } esp_mqtt_event_t;
typedef esp_mqtt_event_t *esp_mqtt_event_handle_t;

/* ---- harness control API (implemented in hostrt.c) ---- */
void host_reset_cycle(void);                       /* clear per-cycle capture */
void host_bus_set_reply(const uint8_t *b, int n);  /* what the RS-485 bus answers to the next read request (n=0: silence) */
void host_adc_set_volts(double v);                 /* voltage present at the ADC input pins */
const char *host_log_capture(void);                /* E and W lines of this cycle, one per line */
int host_pub_count(void);
const char *host_pub_topic(void);
const char *host_pub_data(void);
int host_pub_qos(void);
int host_pub_retain(void);
int host_pub_len(void);
extern uint16_t host_last_ads_config;
extern int host_last_tx_len;
extern uint8_t host_last_tx[32];
