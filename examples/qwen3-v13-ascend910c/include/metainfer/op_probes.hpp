#pragma once

#include <string>
#include <vector>

namespace metainfer {

// ---------------------------------------------------------------------------
// Iteration-10 W0.3: CHILD-PROCESS candidate-op probes.
//
// Lesson carried from iteration 9: a *failed* aclnnIncreFlashAttention prepare
// corrupts the calling thread's aclnn executor teardown, and a
// launched-but-never-completing kernel hangs the device stream.  Therefore no
// op that the served path has never used may be first tried inside the serving
// process.  Every candidate is instead exercised here, in a process forked by
// tools/probe_op.sh with a hard 10 s watchdog:
//
//   * own aclInit / aclrtSetDevice(0) / stream (AscendDevice singleton);
//   * synthetic fixtures only -- no GGUF load, no model weights, no KV pool;
//   * the op is compared against a locally computed host reference;
//   * the verdict is written to the JSON path (and flushed) after EVERY
//     variant, so a hang still leaves the earlier verdicts on disk;
//   * _exit(0) when the op is usable, _exit(1) otherwise.
//
// Registered names (plan.md W0.3):
//   add_rms_norm_cast, swi_glu, qkv_rms_norm_rope_cache, gather_pa_kv_cache,
//   fused_infer_attention_score_v4, fused_infer_attention_score_v5,
//   mm_fp16_out, aclgraph_capture
// ---------------------------------------------------------------------------

const std::vector<std::string>& op_probe_names();
bool is_op_probe_name(const std::string& name);

// Runs the named probe and writes {"op","ok","reason","worst_abs","worst_rel",
// "extra"} to `json_path` (empty path => stdout only).  Returns the process
// exit code (0 = verified usable).  Never returns when the op hangs: the
// wrapper's watchdog kills the child.
int run_op_probe(const std::string& name, const std::string& json_path);

// ---- parent side ----------------------------------------------------------
// Forks/execs THIS binary once per name (`--probe-op=<name> --probe-json=<p>`),
// reaps every child under a hard watchdog and SIGKILLs a straggler.  Must be
// called BEFORE the parent initialises ACL, so no device state is inherited by
// a fork.  Only the PID this call forked is ever signalled.
//
// A child that times out, is killed, exits non-zero, or fails to leave a
// parsable verdict is recorded as ok=false: the serving path may not launch an
// op whose child verdict is not ok=true.
bool run_child_op_probes(const std::vector<std::string>& names, int timeout_ms);
bool child_probe_ok(const std::string& name);
// True when a verdict for `name` exists in THIS process.  The numeric-test
// binary never forks child probes, so a missing verdict must not be read as a
// rejection: it means "not probed here" (iteration-11 C4 gate).
bool child_probe_known(const std::string& name);
std::string child_probe_reason(const std::string& name);
// {name: {"ok":bool,"reason":string,"wall_ms":int}} for /v1/models evidence.
class JsonValue;
void child_probe_verdicts_json(class JsonValue* out);

}  // namespace metainfer
