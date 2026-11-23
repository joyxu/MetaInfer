# V7 Quality Follow-up (iteration 7)

Base: iteration 6, which passed all 12 suites and the final audit (quality iteration).
This iteration closes the two residual high-value issues from the iteration-6 review.

## Implemented
1. **Explicit device reset before exit** (`src/main.cpp`): after `engine.shutdown()` and
   `waiter.stop()`, call `AscendDevice::instance().shutdown()` while CANN libraries are fully
   alive.  This prevents the static-destructor `aclrtResetDevice` path from running after
   libprofimpl's statics are destroyed.  Verified under
   `MALLOC_CHECK_=3 MALLOC_PERTURB_=165`: c=16 load, SIGTERM, exit 0, no glibc marker.
2. **Curly-apostrophe contraction fix** (`src/bpe_pretokenizer.cpp:81`):
   `"\xe2\x80\x99d"` -> `"\xe2\x80\x99" "d"`; added a `we’d go` round-trip to G5.
3. Retained all iteration-6 quality fixes: joinable `SignalWaiter`, single-owner teardown,
   atomic `ready_` + shutdown mutex, G5 fixed expectations, monotonic `max_observed_batch_size`
   (+ observation/source/window/reset fields), G15-G17 gates, clean-stop marker scan.

## Evidence
- G5 selftest: exit 0, `passed:true`, no failures.
- Poison-env c=16 load + SIGTERM: exit 0, `shutdown complete`, zero glibc/abort markers.
- Iteration-6 soak: 128 c=16 requests, 0 errors, 637-860 tok/s (host variance), clean stop.
- G14: 759.4 tok/s, 0 errors, max_observed_batch_size 16, clean stop.
- E iteration 6: 418.87 tok/s (45 mixed prompts), 0 errors.

## Remaining (next quality pass)
- G18: queue saturation (503 + Retry-After), queue timeout, KV/OOM rejection, >=100-request soak.
- Banner duplicate dense-KV labels (I-7).
- Performance: c=1 regression / ITL; device sampling / fused paged attention / ACLGraph.
