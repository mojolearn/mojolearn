/* SPDX-License-Identifier: Apache-2.0 */
/* A SMALL JSON READER FOR THE DIGEST CASES (lane thin3-g1): cases.json "digests" read by the C and C++ runners, which
 * have no JSON library. The whole document into one arena of nodes, pre-order: a container's items are the nodes that
 * follow it (item k's subtree ends at its `next`), an object's item carrying its key. A string's escapes are decoded
 * (\u0000 kept as the NUL byte, its length kept beside it; a surrogate pair joined to one UTF-8 character); a number
 * keeps its own text (read exactly as an int or a double by the tag that says which). Bounds-checked: a malformed
 * document, a short string or escape, or text after the value is an error with the byte it stopped at. Plain C11
 * (static functions; the C++ runner includes it too). Layout only: no value of the product is computed here. */
#ifndef XL_JSON_H
#define XL_JSON_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char kind;      /* n t f d s a o */
    char *text;     /* s: the decoded bytes (NUL-ended, may hold NUL); d: the number's own text */
    size_t length;  /* s / d: the bytes of text */
    char *key;      /* an object's item: its key (decoded, NUL-ended) */
    size_t key_length;
    int64_t count;  /* a / o: the items */
    int64_t next;   /* the node after this one's subtree */
} xj_node;

typedef struct {
    xj_node *nodes;
    int64_t n;
    int64_t cap;
    const char *s;
    size_t len;
    size_t at;
    char error[256];
} xj_doc;

static int64_t xj_push(xj_doc *d) {
    if (d->n == d->cap) {
        int64_t cap = d->cap ? 2 * d->cap : 256;
        xj_node *grown = (xj_node *)realloc(d->nodes, (size_t)cap * sizeof(xj_node));
        if (grown == NULL) return -1;
        d->nodes = grown;
        d->cap = cap;
    }
    memset(&d->nodes[d->n], 0, sizeof(xj_node));
    return d->n++;
}

static int xj_fail(xj_doc *d, const char *what) {
    if (d->error[0] == '\0') snprintf(d->error, sizeof d->error, "cases.json: %s at byte %zu", what, d->at);
    return 0;
}

static void xj_space(xj_doc *d) {
    while (d->at < d->len && (d->s[d->at] == ' ' || d->s[d->at] == '\t' || d->s[d->at] == '\n' || d->s[d->at] == '\r'))
        d->at++;
}

static int xj_hex4(xj_doc *d, uint32_t *out) {
    uint32_t v = 0;
    if (d->at + 4 > d->len) return xj_fail(d, "a short \\u escape");
    for (int k = 0; k < 4; k++) {
        char c = d->s[d->at++];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        else return xj_fail(d, "a \\u escape that is no hex");
    }
    *out = v;
    return 1;
}

/* A string at d->at (its opening quote) into a new NUL-ended buffer; *length its bytes. 0 on a malformed one. */
static int xj_string(xj_doc *d, char **out, size_t *length) {
    if (d->at >= d->len || d->s[d->at] != '"') return xj_fail(d, "no string");
    d->at++;
    char *buf = (char *)malloc(d->len - d->at + 1); /* the decoded text is never longer than what is left */
    if (buf == NULL) return xj_fail(d, "no memory");
    size_t j = 0;
    for (;;) {
        if (d->at >= d->len) {
            free(buf);
            return xj_fail(d, "a string that does not end");
        }
        char c = d->s[d->at++];
        if (c == '"') break;
        if (c != '\\') {
            buf[j++] = c;
            continue;
        }
        if (d->at >= d->len) {
            free(buf);
            return xj_fail(d, "an escape that does not end");
        }
        char e = d->s[d->at++];
        uint32_t code = 0;
        switch (e) {
        case '"': buf[j++] = '"'; break;
        case '\\': buf[j++] = '\\'; break;
        case '/': buf[j++] = '/'; break;
        case 'b': buf[j++] = '\b'; break;
        case 'f': buf[j++] = '\f'; break;
        case 'n': buf[j++] = '\n'; break;
        case 'r': buf[j++] = '\r'; break;
        case 't': buf[j++] = '\t'; break;
        case 'u':
            if (!xj_hex4(d, &code)) {
                free(buf);
                return 0;
            }
            if (code >= 0xD800 && code < 0xDC00) {
                uint32_t low = 0;
                if (d->at + 2 > d->len || d->s[d->at] != '\\' || d->s[d->at + 1] != 'u') {
                    free(buf);
                    return xj_fail(d, "a lone surrogate");
                }
                d->at += 2;
                if (!xj_hex4(d, &low)) {
                    free(buf);
                    return 0;
                }
                code = 0x10000 + ((code - 0xD800) << 10) + ((low - 0xDC00) & 0x3FF);
            }
            /* UTF-8 (at most 4 bytes; a \u escape is 6 characters, so the buffer holds it) */
            if (code < 0x80) {
                buf[j++] = (char)code;
            } else if (code < 0x800) {
                buf[j++] = (char)(0xC0 | (code >> 6));
                buf[j++] = (char)(0x80 | (code & 0x3F));
            } else if (code < 0x10000) {
                buf[j++] = (char)(0xE0 | (code >> 12));
                buf[j++] = (char)(0x80 | ((code >> 6) & 0x3F));
                buf[j++] = (char)(0x80 | (code & 0x3F));
            } else {
                buf[j++] = (char)(0xF0 | (code >> 18));
                buf[j++] = (char)(0x80 | ((code >> 12) & 0x3F));
                buf[j++] = (char)(0x80 | ((code >> 6) & 0x3F));
                buf[j++] = (char)(0x80 | (code & 0x3F));
            }
            break;
        default:
            free(buf);
            return xj_fail(d, "an unknown escape");
        }
    }
    buf[j] = '\0';
    *out = buf;
    *length = j;
    return 1;
}

static int xj_value(xj_doc *d, const char *key, size_t key_length, int depth);

static int xj_items(xj_doc *d, int64_t me, char close, int depth) {
    xj_space(d);
    if (d->at < d->len && d->s[d->at] == close) {
        d->at++;
        return 1;
    }
    for (;;) {
        char *key = NULL;
        size_t key_length = 0;
        xj_space(d);
        if (close == '}') {
            if (!xj_string(d, &key, &key_length)) return 0;
            xj_space(d);
            if (d->at >= d->len || d->s[d->at] != ':') {
                free(key);
                return xj_fail(d, "an object item without its ':'");
            }
            d->at++;
        }
        int ok = xj_value(d, key, key_length, depth + 1);
        free(key);
        if (!ok) return 0;
        d->nodes[me].count++;
        xj_space(d);
        if (d->at >= d->len) return xj_fail(d, "a container that does not end");
        char c = d->s[d->at++];
        if (c == close) return 1;
        if (c != ',') return xj_fail(d, "a container's items not separated by ','");
    }
}

static int xj_value(xj_doc *d, const char *key, size_t key_length, int depth) {
    if (depth > 64) return xj_fail(d, "a value nested deeper than 64");
    xj_space(d);
    int64_t me = xj_push(d);
    if (me < 0) return xj_fail(d, "no memory");
    if (key != NULL) {
        d->nodes[me].key = (char *)malloc(key_length + 1);
        if (d->nodes[me].key == NULL) return xj_fail(d, "no memory");
        memcpy(d->nodes[me].key, key, key_length + 1);
        d->nodes[me].key_length = key_length;
    }
    if (d->at >= d->len) return xj_fail(d, "no value");
    char c = d->s[d->at];
    int ok = 1;
    if (c == 'n' || c == 't' || c == 'f') {
        const char *word = c == 'n' ? "null" : c == 't' ? "true" : "false";
        size_t n = strlen(word);
        if (d->at + n > d->len || memcmp(d->s + d->at, word, n) != 0) return xj_fail(d, "an unknown word");
        d->at += n;
        d->nodes[me].kind = c;
    } else if (c == '"') {
        d->nodes[me].kind = 's';
        char *text = NULL;
        size_t length = 0;
        ok = xj_string(d, &text, &length);
        d->nodes[me].text = text;
        d->nodes[me].length = length;
    } else if (c == '-' || (c >= '0' && c <= '9')) {
        size_t start = d->at;
        while (d->at < d->len && strchr("+-.eE0123456789", d->s[d->at]) != NULL && d->s[d->at] != '\0') d->at++;
        d->nodes[me].kind = 'd';
        d->nodes[me].length = d->at - start;
        d->nodes[me].text = (char *)malloc(d->nodes[me].length + 1);
        if (d->nodes[me].text == NULL) return xj_fail(d, "no memory");
        memcpy(d->nodes[me].text, d->s + start, d->nodes[me].length);
        d->nodes[me].text[d->nodes[me].length] = '\0';
    } else if (c == '[' || c == '{') {
        d->at++;
        d->nodes[me].kind = c == '[' ? 'a' : 'o';
        ok = xj_items(d, me, c == '[' ? ']' : '}', depth);
    } else {
        return xj_fail(d, "no value");
    }
    d->nodes[me].next = d->n;
    return ok;
}

static void xj_free(xj_doc *d) {
    for (int64_t i = 0; i < d->n; i++) {
        free(d->nodes[i].text);
        free(d->nodes[i].key);
    }
    free(d->nodes);
    d->nodes = NULL;
    d->n = d->cap = 0;
}

/* Reads `path` whole into `d` (node 0 the document). 0 with d->error on failure. */
static int xj_read(xj_doc *d, const char *path) {
    memset(d, 0, sizeof *d);
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        snprintf(d->error, sizeof d->error, "cannot open %s", path);
        return 0;
    }
    char *s = NULL;
    size_t len = 0, cap = 0;
    for (;;) {
        if (len == cap) {
            cap = cap ? 2 * cap : 65536;
            char *grown = (char *)realloc(s, cap);
            if (grown == NULL) {
                free(s);
                fclose(f);
                snprintf(d->error, sizeof d->error, "no memory for %s", path);
                return 0;
            }
            s = grown;
        }
        size_t got = fread(s + len, 1, cap - len, f);
        len += got;
        if (got == 0) break;
    }
    fclose(f);
    d->s = s;
    d->len = len;
    int ok = xj_value(d, NULL, 0, 0);
    xj_space(d);
    if (ok && d->at != d->len) ok = xj_fail(d, "text after the document");
    d->s = NULL;
    free(s);
    if (!ok) xj_free(d);
    return ok;
}

/* Item k of container `node` (-1 past its count). */
static int64_t xj_at(const xj_doc *d, int64_t node, int64_t k) {
    if (node < 0 || (d->nodes[node].kind != 'a' && d->nodes[node].kind != 'o') || k < 0 || k >= d->nodes[node].count)
        return -1;
    int64_t at = node + 1;
    for (int64_t i = 0; i < k; i++) at = d->nodes[at].next;
    return at;
}

/* Object `node`'s item by key (-1 when absent). */
static int64_t xj_get(const xj_doc *d, int64_t node, const char *key) {
    if (node < 0 || d->nodes[node].kind != 'o') return -1;
    for (int64_t k = 0, at = node + 1; k < d->nodes[node].count; k++, at = d->nodes[at].next) {
        if (d->nodes[at].key != NULL && strcmp(d->nodes[at].key, key) == 0) return at;
    }
    return -1;
}

#endif /* XL_JSON_H */
