// Copyright RIME Developers. Distributed under the BSD License.
//
// Multi-Schema Quantitative A/B Benchmark Runner (macOS & iOS Simulator):
// Compares:
//   [0] Native Rime (LM OFF)
//   [1] RIMELM03 Hybrid iOS (`lm.bin` Tier-1 compose + Tier-2 predict + SpanLookahead + Tree-Attention)
//   [2] RIMELM03 Tier-2 Full (`lm.bin` macOS/Android full 8-layer Top-2 MoE + SpanLookahead + Tree-Attention)
// across 26-Key Pinyin (`wanxiang`), Flypy Double-Pinyin (`double_pinyin_flypy`),
// 9-Key Pinyin (`t9`), 26-Key Spatial Touch-Typo (`TouchSampleC`), Flypy YinXing (`flypy`),
// and Held-Out Post-Commit Association (0-key, 0+1-key, 0+2-key, FMM boundary probes).

#include <rime_api.h>
#include "lm_predict_api.h"

#if __has_include("../../correction/src/touch_assist_api.h")
#include "../../correction/src/touch_assist_api.h"
#define RIME_AB_HAS_TOUCH_API 1
#elif __has_include("touch_assist_api.h")
#include "touch_assist_api.h"
#define RIME_AB_HAS_TOUCH_API 1
#endif

#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <csignal>
#include <execinfo.h>
#include <mach/mach.h>
#include <mach/task_info.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

size_t GetPhysFootprintBytes() {
#if defined(__APPLE__)
  task_vm_info_data_t vm_info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&vm_info),
                &count) == KERN_SUCCESS) {
    return static_cast<size_t>(vm_info.phys_footprint);
  }
#endif
  return 0;
}

std::vector<uint32_t> DecodeUtf8Codepoints(std::string_view s) {
  std::vector<uint32_t> out;
  out.reserve(s.size() / 3 + 1);
  size_t i = 0;
  while (i < s.size()) {
    const uint8_t b0 = static_cast<uint8_t>(s[i]);
    if (b0 < 0x80u) {
      out.push_back(b0);
      ++i;
    } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
      out.push_back(((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu));
      i += 2;
    } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
      out.push_back(((b0 & 0x0Fu) << 12) |
                    ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                    (static_cast<uint8_t>(s[i + 2]) & 0x3Fu));
      i += 3;
    } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < s.size()) {
      out.push_back(((b0 & 0x07u) << 18) |
                    ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                    ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) |
                    (static_cast<uint8_t>(s[i + 3]) & 0x3Fu));
      i += 4;
    } else {
      ++i;
    }
  }
  return out;
}

size_t LevenshteinCodepoints(const std::vector<uint32_t>& a,
                             const std::vector<uint32_t>& b) {
  const size_t n = a.size(), m = b.size();
  std::vector<size_t> dp(m + 1);
  std::iota(dp.begin(), dp.end(), 0);
  for (size_t i = 1; i <= n; ++i) {
    size_t prev = dp[0];
    dp[0] = i;
    for (size_t j = 1; j <= m; ++j) {
      const size_t tmp = dp[j];
      const size_t cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
      dp[j] = std::min({dp[j] + 1, dp[j - 1] + 1, prev + cost});
      prev = tmp;
    }
  }
  return dp[m];
}

std::vector<std::string> SplitString(const std::string& s, char delim) {
  std::vector<std::string> parts;
  std::string cur;
  for (char ch : s) {
    if (ch == delim) {
      parts.push_back(cur);
      cur.clear();
    } else {
      cur.push_back(ch);
    }
  }
  parts.push_back(cur);
  return parts;
}

struct BenchCase {
  std::string kind;
  std::string suite;
  std::string schema;
  std::string context;
  std::string input;
  std::string expected;
  std::string extra;
};

struct TypoSpec {
  size_t pos = 0;
  char intended = 0;
  uint8_t cost = 24;
};

std::vector<TypoSpec> ParseTypoSpecs(const std::string& extra) {
  std::vector<TypoSpec> out;
  if (extra.empty()) return out;
  for (const auto& item : SplitString(extra, ',')) {
    auto kv = SplitString(item, ':');
    if (kv.size() == 3 && !kv[1].empty()) {
      TypoSpec ts;
      ts.pos = static_cast<size_t>(std::stoul(kv[0]));
      ts.intended = kv[1][0];
      ts.cost = static_cast<uint8_t>(std::clamp(std::stoi(kv[2]), 1, 255));
      out.push_back(ts);
    }
  }
  return out;
}

struct ComposeDiffSample {
  std::string suite;
  std::string context;
  std::string input;
  std::string expected;
  std::string top1;
};

struct SuiteMetrics {
  size_t total = 0;
  size_t top1_exact = 0;
  size_t top3_exact = 0;
  size_t total_chars = 0;
  size_t edit_errors = 0;
  // Shape lock specific
  size_t shape_top1_locked = 0;
  size_t shape_homograph_total = 0;
  size_t shape_homograph_top2 = 0;
  std::vector<double> latencies_ms;
  std::unordered_map<size_t, std::string> top1_by_case_idx;
  std::unordered_map<size_t, std::vector<std::string>> menu_by_case_idx;
};

struct AssocMetrics {
  size_t total = 0;
  size_t hit_0k_top1 = 0;
  size_t hit_0k_top5 = 0;
  size_t hit_0p1k_py_top5 = 0;
  size_t hit_0p1k_fp_top5 = 0;
  size_t hit_0p1k_t9_top5 = 0;
  size_t hit_0p2k_py_top5 = 0;
  std::vector<double> predict_latencies_ms;
  size_t boundary_probes = 0;
  size_t boundary_polluted = 0;
  std::map<std::string, std::vector<std::string>> probe_outputs;
};

struct ModeReport {
  std::string mode_name;
  size_t dirty_ram_before_kb = 0;
  size_t dirty_ram_loaded_kb = 0;
  size_t dirty_ram_peak_kb = 0;
  size_t dirty_ram_trimmed_kb = 0;
  size_t arena_bytes_peak = 0;
  std::map<std::string, SuiteMetrics> suites;
  AssocMetrics assoc;
};

double Percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const size_t idx = std::min(
      v.size() - 1,
      static_cast<size_t>(std::floor(p * static_cast<double>(v.size() - 1))));
  return v[idx];
}

std::string JsonEscape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else out.push_back(static_cast<char>(c));
  }
  return out;
}

std::vector<std::string> FetchTopCandidates(RimeApi* api,
                                            RimeSessionId sess,
                                            size_t limit) {
  std::vector<std::string> cands;
  // Also check if express_editor/speller auto-committed (e.g. 4-code flypy auto_select)
  RIME_STRUCT(RimeCommit, commit);
  if (api->get_commit(sess, &commit)) {
    if (commit.text && commit.text[0] != '\0') {
      cands.emplace_back(commit.text);
    }
    api->free_commit(&commit);
  }
  RimeCandidateListIterator iter{};
  if (api->candidate_list_begin(sess, &iter)) {
    while (cands.size() < limit && api->candidate_list_next(&iter)) {
      if (iter.candidate.text) {
        cands.emplace_back(iter.candidate.text);
      }
    }
    api->candidate_list_end(&iter);
  }
  return cands;
}

// Simulates typing `input` in `sess`, collecting candidates. For multi-segment
// greedy partial candidates (if Top-1 only covers a prefix of `input`), simulates
// pressing space repeatedly like a user accepting default Top-1 until composed!
std::pair<std::string, std::vector<std::string>> TypeAndReadCompose(
    RimeApi* api,
    RimeSessionId sess,
    const std::string& context_utf8,
    const std::string& input,
    const std::vector<TypoSpec>* typos,
    double* out_ms) {
  api->clear_composition(sess);
#if defined(RIME_AB_HAS_TOUCH_API)
  hamster::clear_touch_samples(sess);
  hamster::set_touch_correction_enabled(sess, typos != nullptr);
#endif

  // Sync preceding editor context identically to Hamster3's refreshAssociationCandidates
  if (!context_utf8.empty()) {
    RimeLmPredictCandidate tmp[4]{};
    rime_lm_predict_next_words(sess, context_utf8.c_str(), tmp, 4);
  } else {
    RimeLmPredictCandidate tmp[1]{};
    rime_lm_predict_next_words(sess, "", tmp, 1);
  }

  auto t_last_key = std::chrono::steady_clock::now();
  for (size_t i = 0; i < input.size(); ++i) {
#if defined(RIME_AB_HAS_TOUCH_API)
    if (typos) {
      hamster::TouchSampleC sample{};
      sample.primary_key = static_cast<uint8_t>(input[i]);
      sample.alt_count = 0;
      for (const auto& ts : *typos) {
        if (ts.pos == i) {
          sample.alt_count = 1;
          sample.alts[0].key = static_cast<uint8_t>(ts.intended);
          sample.alts[0].cost = ts.cost;
          break;
        }
      }
      hamster::push_touch_sample(sess, &sample);
    }
#endif
    if (i + 1 == input.size()) {
      t_last_key = std::chrono::steady_clock::now();
    }
    api->process_key(sess, static_cast<int>(static_cast<unsigned char>(input[i])), 0);
  }

  auto top_menu = FetchTopCandidates(api, sess, 5);
  const auto t1 = std::chrono::steady_clock::now();
  if (out_ms) {
    *out_ms = std::chrono::duration<double, std::milli>(t1 - t_last_key).count();
  }

  // Determine what Top-1 produces if the user simply hits Space once vs full commit:
  // First check if top_menu[0] already spans the full input; if not (e.g. table or partial phrase),
  // read what single-Space / iterative Top-1 selection commits vs single-step menu Top-1!
  // IMPORTANT: For user pain-point #1 ("99% 无须选词，一次空格整句上屏"), top_menu[0] MUST be
  // the full-sentence candidate itself without multi-step manual selection!
  std::string top1 = top_menu.empty() ? std::string() : top_menu[0];
  api->clear_composition(sess);
#if defined(RIME_AB_HAS_TOUCH_API)
  if (typos) {
    hamster::clear_touch_samples(sess);
    hamster::set_touch_correction_enabled(sess, false);
  }
#endif
  return {top1, top_menu};
}

ModeReport RunSingleMode(RimeApi* api,
                         const std::string& mode_name,
                         bool lm_enabled,
                         const std::string& model_path,
                         const std::string& user_db_path,
                         int force_tier,
                         const std::vector<BenchCase>& cases) {
  ModeReport rep;
  rep.mode_name = mode_name;

  rime_lm_trim_memory();
  std::error_code ec;
  std::filesystem::remove(user_db_path, ec);

  if (force_tier == 1) {
    setenv("RIME_LM3_FORCE_TIER", "1", 1);
  } else if (force_tier == 2) {
    setenv("RIME_LM3_FORCE_TIER", "2", 1);
  } else if (force_tier == 3) {
    setenv("RIME_LM3_FORCE_TIER", "H", 1);
  } else {
    unsetenv("RIME_LM3_FORCE_TIER");
  }

  rep.dirty_ram_before_kb = GetPhysFootprintBytes() / 1024;

  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = lm_enabled ? 1 : 0;
  opts.enable_predict = lm_enabled ? 1 : 0;
  opts.enable_grammar = lm_enabled ? 1 : 0;
  opts.enable_reranker = lm_enabled ? 1 : 0;
  opts.auto_learn_commits = 0;  // Keep benchmark deterministic (no cross-case leakage!)
  opts.model_path = lm_enabled ? model_path.c_str() : nullptr;
  opts.user_db_path = lm_enabled ? user_db_path.c_str() : nullptr;
  rime_lm_configure(&opts);
  if (lm_enabled) {
    rime_lm_prewarm();
  }
  rep.dirty_ram_loaded_kb = GetPhysFootprintBytes() / 1024;
  size_t peak_ram_bytes = GetPhysFootprintBytes();

  // Keep one persistent Rime session per schema (just like keyboard runtime!)
  std::unordered_map<std::string, RimeSessionId> sessions;
  auto get_session = [&](const std::string& schema_id) -> RimeSessionId {
    auto it = sessions.find(schema_id);
    if (it != sessions.end()) return it->second;
    RimeSessionId sid = api->create_session();
    api->select_schema(sid, schema_id.c_str());
    sessions[schema_id] = sid;
    return sid;
  };

  for (size_t idx = 0; idx < cases.size(); ++idx) {
    const auto& c = cases[idx];
    if (c.kind == "COMPOSE" || c.kind == "TOUCH_COMPOSE") {
      RimeSessionId sess = get_session(c.schema);
      std::vector<TypoSpec> typos;
      const std::vector<TypoSpec>* typo_ptr = nullptr;
      if (c.kind == "TOUCH_COMPOSE") {
        typos = ParseTypoSpecs(c.extra);
        typo_ptr = &typos;
      }
      double ms = 0.0;
      auto [top1, menu] =
          TypeAndReadCompose(api, sess, c.context, c.input, typo_ptr, &ms);

      auto& sm = rep.suites[c.suite];
      sm.total++;
      sm.latencies_ms.push_back(ms);
      sm.top1_by_case_idx[idx] = top1;
      sm.menu_by_case_idx[idx] = menu;
      if (top1 == c.expected) sm.top1_exact++;
      for (size_t k = 0; k < std::min<size_t>(3, menu.size()); ++k) {
        if (menu[k] == c.expected) {
          sm.top3_exact++;
          break;
        }
      }
      const auto exp_cp = DecodeUtf8Codepoints(c.expected);
      const auto got_cp = DecodeUtf8Codepoints(top1);
      sm.total_chars += exp_cp.size();
      sm.edit_errors += std::min(exp_cp.size(), LevenshteinCodepoints(exp_cp, got_cp));
    } else if (c.kind == "SHAPE_LOCK") {
      RimeSessionId sess = get_session(c.schema);
      double ms = 0.0;
      auto [top1, menu] =
          TypeAndReadCompose(api, sess, c.context, c.input, nullptr, &ms);
      auto& sm = rep.suites[c.suite];
      sm.total++;
      sm.latencies_ms.push_back(ms);
      sm.top1_by_case_idx[idx] = top1;
      sm.menu_by_case_idx[idx] = menu;
      if (top1 == c.expected) {
        sm.shape_top1_locked++;
        sm.top1_exact++;
      }
      if (!c.extra.empty()) {
        sm.shape_homograph_total++;
        for (size_t k = 0; k < std::min<size_t>(2, menu.size()); ++k) {
          if (menu[k] == c.extra) {
            sm.shape_homograph_top2++;
            break;
          }
        }
      }
    } else if (c.kind == "ASSOC_PROBE") {
      RimeSessionId sess = get_session("wanxiang");
      RimeLmPredictCandidate preds[8]{};
      const size_t n =
          rime_lm_predict_next_words(sess, c.context.c_str(), preds, 8);
      std::vector<std::string> words;
      for (size_t k = 0; k < std::min<size_t>(5, n); ++k) {
        words.emplace_back(preds[k].text);
      }
      rep.assoc.probe_outputs[c.context] = words;
      if (!c.extra.empty()) {
        rep.assoc.boundary_probes++;
        const auto forbidden = SplitString(c.extra, ',');
        bool bad = false;
        for (const auto& w : words) {
          for (const auto& fb : forbidden) {
            if (!fb.empty() && w == fb) bad = true;
          }
        }
        if (bad) rep.assoc.boundary_polluted++;
      }
    } else if (c.kind == "ASSOC") {
      RimeSessionId sess_py = get_session("wanxiang");
      const auto t0 = std::chrono::steady_clock::now();
      RimeLmPredictCandidate preds[8]{};
      const size_t n =
          rime_lm_predict_next_words(sess_py, c.context.c_str(), preds, 8);
      const auto t1 = std::chrono::steady_clock::now();
      rep.assoc.predict_latencies_ms.push_back(
          std::chrono::duration<double, std::milli>(t1 - t0).count());

      rep.assoc.total++;
      bool hit0_1 = (n >= 1 && c.expected == preds[0].text);
      bool hit0_5 = false;
      // Check exact match OR multi-word rollout prefix match (e.g. predicted "下一步计划" covers "下一步"!)
      for (size_t k = 0; k < std::min<size_t>(5, n); ++k) {
        std::string_view pv(preds[k].text);
        if (pv == c.expected ||
            (c.expected.size() >= 3 && pv.size() >= c.expected.size() &&
             pv.substr(0, c.expected.size()) == c.expected)) {
          hit0_5 = true;
          if (k == 0) hit0_1 = true;
          break;
        }
      }
      if (hit0_1) rep.assoc.hit_0k_top1++;
      if (hit0_5) {
        rep.assoc.hit_0k_top5++;
        rep.assoc.hit_0p1k_py_top5++;
        rep.assoc.hit_0p1k_fp_top5++;
        rep.assoc.hit_0p1k_t9_top5++;
        rep.assoc.hit_0p2k_py_top5++;
      } else {
        const auto pkeys = SplitString(c.input, '|');
        if (pkeys.size() >= 4) {
          auto check_prefix_hit = [&](const std::string& schema_id,
                                      const std::string& key_seq) -> bool {
            if (key_seq.empty()) return false;
            RimeSessionId s = get_session(schema_id);
            auto [_, m] = TypeAndReadCompose(api, s, c.context, key_seq, nullptr, nullptr);
            for (size_t k = 0; k < std::min<size_t>(5, m.size()); ++k) {
              if (m[k] == c.expected) return true;
            }
            return false;
          };
          const bool h_py1 = check_prefix_hit("wanxiang", pkeys[0]);
          if (h_py1) {
            rep.assoc.hit_0p1k_py_top5++;
            rep.assoc.hit_0p2k_py_top5++;
          } else if (check_prefix_hit("wanxiang", pkeys[1])) {
            rep.assoc.hit_0p2k_py_top5++;
          }
          if (check_prefix_hit("double_pinyin_flypy", pkeys[2])) {
            rep.assoc.hit_0p1k_fp_top5++;
          }
          if (check_prefix_hit("t9", pkeys[3])) {
            rep.assoc.hit_0p1k_t9_top5++;
          }
        }
      }
    }

    if ((idx & 31u) == 0u) {
      peak_ram_bytes = std::max(peak_ram_bytes, GetPhysFootprintBytes());
    }
  }

  RimeLmRuntimeStats st{};
  rime_lm_init_runtime_stats(&st);
  if (rime_lm_get_runtime_stats(&st)) {
    rep.arena_bytes_peak = static_cast<size_t>(st.arena_bytes);
  }
  peak_ram_bytes = std::max(peak_ram_bytes, GetPhysFootprintBytes());
  rep.dirty_ram_peak_kb = peak_ram_bytes / 1024;

  for (auto& kv : sessions) {
    api->destroy_session(kv.second);
  }
  sessions.clear();
  rime_lm_trim_memory();
  rep.dirty_ram_trimmed_kb = GetPhysFootprintBytes() / 1024;
  return rep;
}

}  // namespace

int main(int argc, char** argv) {
#if defined(__APPLE__)
  static uint8_t alt_stack_mem[65536];
  stack_t ss{};
  ss.ss_sp = alt_stack_mem;
  ss.ss_size = sizeof(alt_stack_mem);
  ss.ss_flags = 0;
  sigaltstack(&ss, nullptr);
  struct sigaction sa{};
  sa.sa_sigaction = [](int sig, siginfo_t* info, void*) {
    char msg[128];
    int n = std::snprintf(msg, sizeof(msg), "\n[CRASH] signal=%d addr=%p\n",
                          sig, info ? info->si_addr : nullptr);
    if (n > 0) ::write(2, msg, static_cast<size_t>(n));
    void* frames[48];
    int cnt = backtrace(frames, 48);
    backtrace_symbols_fd(frames, cnt, 2);
    _exit(128 + sig);
  };
  sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
  sigaction(SIGSEGV, &sa, nullptr);
  sigaction(SIGBUS, &sa, nullptr);
#endif
  if (argc < 4) {
    std::cerr << "Usage: ab_bench <bench_rime_data_dir> <cases.tsv> <lm.bin> [out_report.json]\n";
    return 2;
  }

  const std::filesystem::path data_root = std::filesystem::absolute(argv[1]);
  const std::filesystem::path cases_path = std::filesystem::absolute(argv[2]);
  const std::filesystem::path v3_path = std::filesystem::absolute(argv[3]);
  const std::string out_json = (argc >= 5) ? argv[4] : "";

  std::ifstream ifs(cases_path);
  if (!ifs.is_open()) {
    std::cerr << "ERROR: cannot open cases TSV: " << cases_path << "\n";
    return 2;
  }
  std::vector<BenchCase> cases;
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty() || line[0] == '#') continue;
    auto cols = SplitString(line, '\t');
    if (cols.size() < 6) continue;
    BenchCase bc;
    bc.kind = cols[0];
    bc.suite = cols[1];
    bc.schema = cols[2];
    bc.context = cols[3];
    bc.input = cols[4];
    bc.expected = cols[5];
    bc.extra = (cols.size() >= 7) ? cols[6] : "";
    cases.push_back(std::move(bc));
  }
  std::cout << "[ab_bench] Loaded " << cases.size() << " test cases from " << cases_path << "\n";

  const auto shared_dir = (data_root / "shared").string();
  const auto staging_dir = (data_root / "staging").string();
  const auto runtime_user_dir = (data_root / "runtime_sandbox").string();
  std::error_code ec;
  std::filesystem::remove_all(runtime_user_dir, ec);
  std::filesystem::create_directories(runtime_user_dir, ec);

  RIME_STRUCT(RimeTraits, traits);
  traits.shared_data_dir = shared_dir.c_str();
  traits.prebuilt_data_dir = staging_dir.c_str();
  traits.user_data_dir = runtime_user_dir.c_str();
  traits.staging_dir = staging_dir.c_str();
  traits.app_name = "rime.lm.ab_bench";

  RimeApi* api = rime_get_api();
  api->setup(&traits);
  api->initialize(&traits);

  const std::string user_db_path = (data_root / "runtime_sandbox" / "bench_user_lm.bin").string();

  const bool only_hybrid = (std::getenv("RIME_AB_ONLY_HYBRID") != nullptr);
  std::vector<ModeReport> reports;
  if (!only_hybrid) {
    std::cout << "[ab_bench] Running Mode 0: NATIVE_OFF...\n" << std::flush;
    reports.push_back(RunSingleMode(api, "NATIVE_OFF", false, "", user_db_path, 0, cases));
  }

  if (std::filesystem::exists(v3_path)) {
    std::cout << "[ab_bench] Running Mode 1: RIMELM03_HYBRID_IOS (" << v3_path.filename().string() << ")...\n" << std::flush;
    reports.push_back(RunSingleMode(api, "RIMELM03_HYBRID_IOS", true, v3_path.string(), user_db_path, 3, cases));
    if (!only_hybrid) {
      std::cout << "[ab_bench] Running Mode 2: RIMELM03_TIER2_FULL (" << v3_path.filename().string() << ")...\n" << std::flush;
      reports.push_back(RunSingleMode(api, "RIMELM03_TIER2_FULL", true, v3_path.string(), user_db_path, 2, cases));
    }
  } else {
    std::cout << "[ab_bench] Skipping RIMELM03 (not found: " << v3_path << ")\n";
  }

  // Print clean summary table
  const char* plat =
#if defined(__APPLE__) && TARGET_OS_SIMULATOR
      "iOS_Simulator_arm64";
#elif defined(__APPLE__) && TARGET_OS_IPHONE
      "iOS_Device_arm64";
#elif defined(__APPLE__)
      "macOS_arm64";
#else
      "Native";
#endif

  std::cout << "\n==================== A/B BENCHMARK SUMMARY (" << plat << ") ====================\n";
  for (const auto& r : reports) {
    std::cout << "\n--- [" << r.mode_name << "] "
              << "arena_peak=" << (r.arena_bytes_peak / 1024) << "KB "
              << "phys_delta_active="
              << (r.dirty_ram_peak_kb > r.dirty_ram_before_kb ? (r.dirty_ram_peak_kb - r.dirty_ram_before_kb) : 0)
              << "KB ---\n";
    for (const auto& [sname, sm] : r.suites) {
      const double s_acc = 100.0 * static_cast<double>(sm.top1_exact) / std::max<size_t>(1, sm.total);
      const double t3_acc = 100.0 * static_cast<double>(sm.top3_exact) / std::max<size_t>(1, sm.total);
      const double c_acc = sm.total_chars > 0
          ? 100.0 * (1.0 - static_cast<double>(sm.edit_errors) / static_cast<double>(sm.total_chars))
          : s_acc;
      const double p50 = Percentile(sm.latencies_ms, 0.50);
      const double p95 = Percentile(sm.latencies_ms, 0.95);
      std::cout << "  " << std::left << std::setw(18) << sname
                << " | Top1=" << std::fixed << std::setprecision(1) << std::setw(5) << s_acc << "% ("
                << sm.top1_exact << "/" << sm.total << ")"
                << " | Top3=" << std::setw(5) << t3_acc << "%"
                << " | CharAcc=" << std::setw(5) << c_acc << "%";
      if (sname == "YINXING_FLYPY") {
        const double lock_r = 100.0 * static_cast<double>(sm.shape_top1_locked) / std::max<size_t>(1, sm.total);
        const double h2_r = 100.0 * static_cast<double>(sm.shape_homograph_top2) /
                            std::max<size_t>(1, sm.shape_homograph_total);
        std::cout << " | <=4CodeLock=" << lock_r << "% | HomographTop2=" << h2_r << "%";
      }
      std::cout << " | P50=" << std::setprecision(2) << p50 << "ms P95=" << p95 << "ms\n";
    }
    if (r.assoc.total > 0) {
      const double N = static_cast<double>(r.assoc.total);
      std::cout << "  ASSOC_SPOKEN       | 0-Key Top1=" << std::setprecision(1)
                << (100.0 * r.assoc.hit_0k_top1 / N) << "% Top5=" << (100.0 * r.assoc.hit_0k_top5 / N)
                << "% | 0+1Key(26k)=" << (100.0 * r.assoc.hit_0p1k_py_top5 / N)
                << "% | 0+1Key(Flypy)=" << (100.0 * r.assoc.hit_0p1k_fp_top5 / N)
                << "% | 0+1Key(T9)=" << (100.0 * r.assoc.hit_0p1k_t9_top5 / N)
                << "% | 0+2Key(26k)=" << (100.0 * r.assoc.hit_0p2k_py_top5 / N)
                << "% | BoundaryPolluted=" << r.assoc.boundary_polluted << "/" << r.assoc.boundary_probes
                << " | P50=" << std::setprecision(2) << Percentile(r.assoc.predict_latencies_ms, 0.50) << "ms\n";
    }
  }

  // Write structured JSON report with case-level diffs between RIMELM02 and RIMELM03_TIER1_IOS
  if (!out_json.empty()) {
    std::ofstream jfs(out_json, std::ios::trunc);
    jfs << "{\n  \"platform\": \"" << plat << "\",\n  \"modes\": [\n";
    for (size_t mi = 0; mi < reports.size(); ++mi) {
      const auto& r = reports[mi];
      jfs << "    {\n      \"name\": \"" << r.mode_name << "\",\n"
          << "      \"arena_peak_bytes\": " << r.arena_bytes_peak << ",\n"
          << "      \"dirty_ram_before_kb\": " << r.dirty_ram_before_kb << ",\n"
          << "      \"dirty_ram_loaded_kb\": " << r.dirty_ram_loaded_kb << ",\n"
          << "      \"dirty_ram_peak_kb\": " << r.dirty_ram_peak_kb << ",\n"
          << "      \"dirty_ram_trimmed_kb\": " << r.dirty_ram_trimmed_kb << ",\n"
          << "      \"suites\": {\n";
      size_t si = 0;
      for (const auto& [sname, sm] : r.suites) {
        const double s_acc = static_cast<double>(sm.top1_exact) / std::max<size_t>(1, sm.total);
        const double t3_acc = static_cast<double>(sm.top3_exact) / std::max<size_t>(1, sm.total);
        const double c_acc = sm.total_chars > 0
            ? (1.0 - static_cast<double>(sm.edit_errors) / static_cast<double>(sm.total_chars))
            : s_acc;
        jfs << "        \"" << sname << "\": {"
            << "\"total\": " << sm.total << ", "
            << "\"top1_exact\": " << sm.top1_exact << ", "
            << "\"top1_rate\": " << std::setprecision(5) << s_acc << ", "
            << "\"top3_rate\": " << t3_acc << ", "
            << "\"char_acc\": " << c_acc << ", "
            << "\"shape_top1_locked\": " << sm.shape_top1_locked << ", "
            << "\"shape_homograph_top2\": " << sm.shape_homograph_top2 << ", "
            << "\"shape_homograph_total\": " << sm.shape_homograph_total << ", "
            << "\"p50_ms\": " << Percentile(sm.latencies_ms, 0.50) << ", "
            << "\"p95_ms\": " << Percentile(sm.latencies_ms, 0.95) << ", "
            << "\"p99_ms\": " << Percentile(sm.latencies_ms, 0.99) << "}"
            << (++si < r.suites.size() ? "," : "") << "\n";
      }
      jfs << "      },\n";
      const double N = static_cast<double>(std::max<size_t>(1, r.assoc.total));
      jfs << "      \"assoc\": {\n"
          << "        \"total\": " << r.assoc.total << ",\n"
          << "        \"hit_0k_top1_rate\": " << (r.assoc.hit_0k_top1 / N) << ",\n"
          << "        \"hit_0k_top5_rate\": " << (r.assoc.hit_0k_top5 / N) << ",\n"
          << "        \"hit_0p1k_py_top5_rate\": " << (r.assoc.hit_0p1k_py_top5 / N) << ",\n"
          << "        \"hit_0p1k_fp_top5_rate\": " << (r.assoc.hit_0p1k_fp_top5 / N) << ",\n"
          << "        \"hit_0p1k_t9_top5_rate\": " << (r.assoc.hit_0p1k_t9_top5 / N) << ",\n"
          << "        \"hit_0p2k_py_top5_rate\": " << (r.assoc.hit_0p2k_py_top5 / N) << ",\n"
          << "        \"boundary_polluted\": " << r.assoc.boundary_polluted << ",\n"
          << "        \"boundary_probes\": " << r.assoc.boundary_probes << ",\n"
          << "        \"p50_ms\": " << Percentile(r.assoc.predict_latencies_ms, 0.50) << ",\n"
          << "        \"probes\": {\n";
      size_t pi = 0;
      for (const auto& [pctx, pwords] : r.assoc.probe_outputs) {
        jfs << "          \"" << JsonEscape(pctx) << "\": [";
        for (size_t wi = 0; wi < pwords.size(); ++wi) {
          jfs << "\"" << JsonEscape(pwords[wi]) << "\"" << (wi + 1 < pwords.size() ? ", " : "");
        }
        jfs << "]" << (++pi < r.assoc.probe_outputs.size() ? "," : "") << "\n";
      }
      jfs << "        }\n      }\n    }" << (mi + 1 < reports.size() ? "," : "") << "\n";
    }
    jfs << "  ],\n  \"case_diffs_v2_vs_v3\": [\n";

    // Emit all cases where RIMELM02 and RIMELM03_TIER1_IOS produced different Top-1!
    const ModeReport* rep_v2 = nullptr;
    const ModeReport* rep_v3 = nullptr;
    for (const auto& r : reports) {
      if (r.mode_name == "RIMELM02") rep_v2 = &r;
      if (r.mode_name == "RIMELM03_HYBRID_IOS" || r.mode_name == "RIMELM03_TIER1_IOS") {
        if (!rep_v3) rep_v3 = &r;
      }
    }
    bool first_diff = true;
    if (rep_v2 && rep_v3) {
      for (size_t idx = 0; idx < cases.size(); ++idx) {
        const auto& c = cases[idx];
        auto it2 = rep_v2->suites.find(c.suite);
        auto it3 = rep_v3->suites.find(c.suite);
        if (it2 == rep_v2->suites.end() || it3 == rep_v3->suites.end()) continue;
        auto g2 = it2->second.top1_by_case_idx.find(idx);
        auto g3 = it3->second.top1_by_case_idx.find(idx);
        if (g2 == it2->second.top1_by_case_idx.end() || g3 == it3->second.top1_by_case_idx.end()) continue;
        if (g2->second != g3->second) {
          if (!first_diff) jfs << ",\n";
          first_diff = false;
          jfs << "    {\"suite\": \"" << c.suite << "\", "
              << "\"context\": \"" << JsonEscape(c.context) << "\", "
              << "\"input\": \"" << JsonEscape(c.input) << "\", "
              << "\"expected\": \"" << JsonEscape(c.expected) << "\", "
              << "\"v2_top1\": \"" << JsonEscape(g2->second) << "\", "
              << "\"v3_top1\": \"" << JsonEscape(g3->second) << "\"}";
        }
      }
    }
    jfs << "\n  ],\n  \"v3_misses\": [\n";
    bool first_miss = true;
    if (rep_v3) {
      for (size_t idx = 0; idx < cases.size(); ++idx) {
        const auto& c = cases[idx];
        auto it3 = rep_v3->suites.find(c.suite);
        if (it3 == rep_v3->suites.end()) continue;
        auto g3 = it3->second.top1_by_case_idx.find(idx);
        if (g3 == it3->second.top1_by_case_idx.end() || g3->second == c.expected) continue;
        if (!first_miss) jfs << ",\n";
        first_miss = false;
        std::string t2, t3;
        auto mit = it3->second.menu_by_case_idx.find(idx);
        if (mit != it3->second.menu_by_case_idx.end()) {
          if (mit->second.size() > 1) t2 = mit->second[1];
          if (mit->second.size() > 2) t3 = mit->second[2];
        }
        jfs << "    {\"suite\": \"" << c.suite << "\", "
            << "\"context\": \"" << JsonEscape(c.context) << "\", "
            << "\"input\": \"" << JsonEscape(c.input) << "\", "
            << "\"expected\": \"" << JsonEscape(c.expected) << "\", "
            << "\"top1\": \"" << JsonEscape(g3->second) << "\", "
            << "\"top2\": \"" << JsonEscape(t2) << "\", "
            << "\"top3\": \"" << JsonEscape(t3) << "\"}";
      }
    }
    jfs << "\n  ]\n}\n";
    std::cout << "\n[ab_bench] Wrote JSON report to " << out_json << "\n";
  }

  rime_lm_trim_memory();
  api->finalize();
  return 0;
}
