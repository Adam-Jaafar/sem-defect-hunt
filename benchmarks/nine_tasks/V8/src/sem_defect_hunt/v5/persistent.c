/* Optional connection reuse over libcurl >= 7.85.0. Build in this directory:
   cc -O2 -fPIC -shared persistent.c -lcurl -o _persistent.so
   Enable with Sandbox(..., persistent=True). A handle belongs to one sandbox.
 */
#include <curl/curl.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    unsigned char *data;
    size_t n, capacity;
} Buffer;

static size_t append(char *data, size_t size, size_t count, void *dst) {
    Buffer *b = (Buffer *)dst;
    if (size == 0 || count > (b->capacity - b->n) / size)
        return 0;
    const size_t n = size * count;
    memcpy(b->data + b->n, data, n);
    b->n += n;
    return n;
}

CURL *new_session(void) { return curl_easy_init(); }
void finish(CURL *h) { if (h) curl_easy_cleanup(h); }

#define SET(k, v) do { if (curl_easy_setopt(h, CURLOPT_##k, v)) goto done; } while (0)
int perform(CURL *h, const char *method, const char *path, const char *body,
            const char *key, unsigned char *data, long capacity, long *info) {
    if (!h || strncmp(path, "/v1/sessions", 12) || strlen(path) > 80 ||
        strlen(key) > 128 || strpbrk(key, "\r\n") || capacity < 1)
        return -1;
    curl_easy_reset(h); /* preserves the connection pool */
    char url[192], header[160];
    snprintf(url, sizeof(url), "https://virtual-sem-hackathon.bracara-photonics.com%s", path);
    snprintf(header, sizeof(header), "X-API-Key: %s", key);
    struct curl_slist *list = curl_slist_append(NULL, header);
    if (!list) return -1;
    Buffer b = {data, 0, (size_t)capacity};
    int result = -1;
    curl_off_t retry = 0;
    if (body) {
        struct curl_slist *extra = curl_slist_append(list, "Content-Type: application/json");
        if (!extra) goto done;
        list = extra;
        SET(POSTFIELDS, body);
    }
    SET(URL, url);
    SET(CUSTOMREQUEST, method);
    SET(PROTOCOLS_STR, "https");
    SET(FOLLOWLOCATION, 0L);
    SET(SSL_VERIFYPEER, 1L);
    SET(SSL_VERIFYHOST, 2L);
    SET(HTTPHEADER, list);
    SET(WRITEFUNCTION, append);
    SET(WRITEDATA, &b);
    SET(TIMEOUT, 90L);
    SET(CONNECTTIMEOUT, 12L);
    SET(NOSIGNAL, 1L);
    result = curl_easy_perform(h);
    curl_easy_getinfo(h, CURLINFO_RESPONSE_CODE, &info[0]);
    curl_easy_getinfo(h, CURLINFO_NUM_CONNECTS, &info[1]);
    info[2] = (long)b.n;
    curl_easy_getinfo(h, CURLINFO_RETRY_AFTER, &retry);
    info[3] = (long)retry;
done:
    curl_easy_reset(h);
    curl_slist_free_all(list);
    return result;
}
