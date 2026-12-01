/* Host shim for src/inc/debug_log.h. The firmware header cannot be built with MSVC because DBG_CHECK
 * and DBG_PTR use GNU statement expressions. The firmware's own rule is that these macros
 * never change control flow and return their argument unchanged; this shim keeps exactly that, keeps
 * the E/W/I macros identical in format, and drops the D/V trace, heap, hex and timing instrumentation. */
#pragma once
#include "host_stubs.h"
#ifndef DBG_TAG
#define DBG_TAG "node"
#endif
#define DBG_ENTER(...) ((void)0)
#define DBG_RET(...) ((void)0)
#define DBG_STEP(...) ((void)0)
#define DBG_TRACE(...) ((void)0)
#define DBG_INFO(fmt, ...) ESP_LOGI(DBG_TAG, "%s: " fmt, __func__, ##__VA_ARGS__)
#define DBG_WARN(fmt, ...) ESP_LOGW(DBG_TAG, "%s: " fmt, __func__, ##__VA_ARGS__)
#define DBG_ERR(fmt, ...) ESP_LOGE(DBG_TAG, "%s: " fmt, __func__, ##__VA_ARGS__)
static inline esp_err_t host_dbg_check(esp_err_t e, const char *what) {
    if (e != ESP_OK) host_log(1, DBG_TAG, "%s failed: %s (0x%x)", what, esp_err_to_name(e), e);
    return e;
}
#define DBG_CHECK(expr, what) host_dbg_check((expr), (what))
#define DBG_PTR(ptr, what) (ptr)
#define DBG_HEAP(label) ((void)0)
#define DBG_HEX(label, buf, len) ((void)0)
#define DBG_TIC(v) int64_t v = 0
#define DBG_TOC(v, label) ((void)(v))
#define PH_SECRET(s) "<redacted>"
