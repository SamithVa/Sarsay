/* Sarsay Khmer phonetic input engine: C interface (engine-rs, staticlib libsarsay.a). */
#ifndef SARSAY_H
#define SARSAY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SarsayEngine SarsayEngine;

typedef struct {
    const char *text;  /* UTF-8 candidate text */
    uint32_t used;     /* buffer characters (Unicode scalars) the candidate covers */
    uint8_t full;      /* 1 = converts the whole buffer, 0 = prefix word */
} SarsayCandidate;

/* Load a model (sarsay_<tag>.bin). NULL on failure, with a message in err. */
SarsayEngine *sarsay_open(const char *path, char *err, size_t err_len);
void sarsay_close(SarsayEngine *engine);

/* Candidates for the whole uncommitted Latin buffer. *out stays valid until the next
   call on this engine. Not thread-safe: use one engine per thread or a serial queue. */
size_t sarsay_decode(SarsayEngine *engine, const char *buffer, const char *context,
                     const SarsayCandidate **out);

void sarsay_reset(SarsayEngine *engine);

#ifdef __cplusplus
}
#endif
#endif
