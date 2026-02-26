# Auto-GIT Pipeline Runs — Evolution & Improvement Log

> **27 pipeline runs** from Feb 22 to Feb 26, 2026, showing the complete evolution of Auto-GIT's code generation pipeline from early prototype to production-grade system.

**Auto-GIT** is an autonomous AI code generation pipeline: **Research → Multi-Agent Debate → Code Generation → Validation → Auto-Fix → GitHub Publishing**. It uses local + cloud LLMs (Ollama, OpenRouter, Groq) to research ideas, debate solutions with 3 AI experts, generate multi-file Python projects, validate them, and fix bugs automatically.

This repo contains the **raw, unedited outputs** of every pipeline run — nothing was manually changed. Each `pass-XX-name/` folder is exactly what the pipeline produced.

---

## Quick Stats

| Metric | First Run (Pass 1) | Latest Run (Pass 27) | Improvement |
|--------|-------------------|---------------------|-------------|
| **Files generated** | 7 | 8 | Consistent |
| **Total lines** | 712 | 2,018 | **2.8x more** |
| **Has main.py** | No | Yes (12,728 bytes) | Entry point |
| **Has README** | Yes | Yes | Consistent |
| **Syntax valid** | Partial | 100% (all files) | Major |
| **Runtime status** | N/A (no main) | Crashes (SQL mismatch) | In progress |
| **Pipeline time** | Unknown | ~30 min | Optimized |

---

## Pipeline Evolution Timeline

### Phase 1: Early Prototype (Passes 1-7) — Feb 22, 2026
> The pipeline was in its infancy. No `main.py`, no entry point, basic code snippets only.

### Phase 2: First Working Code (Passes 8-12) — Feb 22-24, 2026
> Pipeline started generating `main.py` with entry points. Still small files, many truncation issues.

### Phase 3: Multi-Agent Debate Era (Passes 13-17) — Feb 24-25, 2026
> Code Review Agent added. More complete files, 1000+ lines. Truncation and placeholder bugs detected and fixed.

### Phase 4: Complex Projects (Passes 18-23) — Feb 25, 2026
> Real-world project types: sentiment analysis, CLI apps, password managers. 2000-3000+ lines. API mismatch bugs found and fixed.

### Phase 5: Speed & Quality Optimization (Passes 24-27) — Feb 26, 2026
> Pipeline speed reduced from hours to ~30 minutes. Shadow file detection, post-extraction validation, model profile curation.

---

## All 27 Passes — Detailed Log

### Pass 1: Test Run
- **Date**: 2026-02-22 19:38
- **Files**: 7 Python files, 712 lines
- **Folder**: `pass-01-test_run/`
- **Description**: First-ever pipeline test. Generated ML training scaffolding (dataset.py, model.py, train.py, evaluate.py, etc.). No `main.py` entry point.
- **Status**: Partial generation — no entry point, files are standalone modules
- **Errors**: No main.py, no unified execution
- **What we learned**: Pipeline needs to generate a main.py entry point

---

### Pass 2: Quantum-Inspired Analog Attention (QIAA)
- **Date**: 2026-02-22 20:50
- **Files**: 3 Python files, 452 lines
- **Folder**: `pass-02-quantum-inspired-analog-attention-qiaa/`
- **Description**: Research-grade quantum attention mechanism implementation
- **Status**: Code generated but no main.py
- **Errors**: No entry point, research-only output
- **What we learned**: Need structured file planning with entry point requirement

---

### Pass 3: Adaptive Sparse Matrix Multiplication (ASMM)
- **Date**: 2026-02-22 21:12
- **Files**: 3 Python files, 465 lines
- **Folder**: `pass-03-adaptive-sparse-matrix-multiplication-asmm-on-reconfigurable-gpu/`
- **Description**: GPU-optimized sparse matrix multiplication
- **Status**: Code generated but no main.py
- **Errors**: No entry point
- **What we learned**: Same issue as Pass 2 — pipeline didn't enforce main.py

---

### Pass 4: Hybrid GPU Load Balancer (HGLB)
- **Date**: 2026-02-22 21:48
- **Files**: 4 Python files, 658 lines
- **Folder**: `pass-04-hybrid-gpu-load-balancer-hglb/`
- **Description**: Load balancing system for heterogeneous GPU clusters
- **Status**: Code generated but no main.py
- **Errors**: No entry point
- **What we learned**: Consistent pattern — pipeline generating library code, not applications

---

### Pass 5: Adaptive Heterogeneous GPU Resource Allocator (AHRATOR)
- **Date**: 2026-02-22 22:08
- **Files**: 2 Python files, 357 lines
- **Folder**: `pass-05-adaptive-heterogeneous-gpu-resource-allocator-ahrator/`
- **Description**: GPU resource allocation with heterogeneous hardware support
- **Status**: Code generated but no main.py
- **Errors**: No entry point, only 2 files generated
- **What we learned**: Need minimum file count enforcement

---

### Pass 6: Autonomous Multimodal LLM Inference Engine (AMILE)
- **Date**: 2026-02-22 22:41
- **Files**: 3 Python files, 397 lines
- **Folder**: `pass-06-autonomous-multimodal-llm-inference-engine-amile/`
- **Description**: Multi-modal inference engine for LLMs
- **Status**: Code generated but no main.py
- **Errors**: No entry point
- **What we learned**: Need to add main.py requirement to code generation prompt

---

### Pass 7: ASTRA Anomaly Detection for GPU Clusters
- **Date**: 2026-02-22 23:12
- **Files**: 2 Python files, 344 lines
- **Folder**: `pass-07-astra-anomaly-detection-and-fault-tolerance-system-for-gpu-clusters/`
- **Description**: Fault tolerance and anomaly detection for GPU clusters
- **Status**: Code generated but no main.py
- **Errors**: No entry point, only 2 files
- **What we learned**: Pipeline needs structural requirements enforcement

---

### Pass 8: Bias-Aware LLM Patch Framework ⭐ *First main.py!*
- **Date**: 2026-02-22 23:52
- **Files**: 5 Python files, 261 lines
- **Folder**: `pass-08-bias-aware-llm-patch-framework/`
- **Description**: Framework for detecting and patching bias in LLM outputs. **First run with a main.py entry point!**
- **Status**: Has main.py (4,302 bytes) — milestone!
- **Errors**: Small files, limited functionality
- **Fix applied**: Added main.py generation requirement to pipeline prompts
- **What we learned**: Prompt engineering works — explicit requirements get followed

---

### Pass 9: Hierarchical Spike Memory Architecture (HISMAC-R)
- **Date**: 2026-02-23 11:14
- **Files**: 6 Python files, 701 lines
- **Folder**: `pass-09-hierarchical-spike-memory-architecture-with-compression-and-coherent-routing-hismac-r/`
- **Description**: Neuromorphic computing — hierarchical spike-based memory with compression
- **Status**: Has main.py. Code quality improving.
- **Errors**: main.py was truncated (97 lines, ended mid-function), no `__main__` guard
- **Fix applied**: Added TRUNCATED bug type to code_review_agent, added MISSING_ENTRY_POINT check
- **What we learned**: LLMs truncate long files — need truncation detection

---

### Pass 10: Hierarchical Event-Driven Spike Cache (HESC)
- **Date**: 2026-02-23 15:21
- **Files**: 4 Python files, 328 lines
- **Folder**: `pass-10-hierarchical-event-driven-spike-cache-hesc/`
- **Description**: Event-driven caching system for spiking neural networks
- **Status**: Has main.py (4,182 bytes)
- **Errors**: DEAD_LOGIC: fire() called after step() — step() resets voltage to 0, so fire() always returns False
- **Fix applied**: Added DEAD_LOGIC bug type to code_review_agent
- **What we learned**: Semantic bugs (correct syntax, wrong logic) are harder to catch than structural ones

---

### Pass 11: Adaptive LIF Sub-100mV Mixed-Signal Neuron (ALLIF)
- **Date**: 2026-02-23 22:56
- **Files**: 5 Python files, 465 lines
- **Folder**: `pass-11-adaptive-lif-sub100mv-mixedsignal-neuron-allif/`
- **Description**: Low-voltage neuromorphic neuron simulation
- **Status**: Has main.py (4,168 bytes)
- **Errors**: Similar structural issues to earlier SNN runs
- **What we learned**: Domain-specific code (neuromorphic) requires domain-specific validation

---

### Pass 12: Leakage-Optimized Sub-Nanosecond Spiking Neuron (LOSN)
- **Date**: 2026-02-24 00:20
- **Files**: 5 Python files, 453 lines
- **Folder**: `pass-12-leakageoptimized-subnanosecond-spiking-neuron-losn/`
- **Description**: Ultra-fast spiking neuron with leakage optimization
- **Status**: Has main.py (5,411 bytes) — growing larger
- **Errors**: STUB_BODY issues — some functions were just `pass` or `raise NotImplementedError`
- **Fix applied**: Added STUB_BODY detection to code_review_agent
- **What we learned**: LLMs generate stubs when context window is pressured

---

### Pass 13: Dynamic Depth-Gating Transformer (DDGT) ⭐ *Most files so far*
- **Date**: 2026-02-24 23:18
- **Files**: 12 Python files, 818 lines
- **Folder**: `pass-13-dynamic-depth-gating-transformer-ddgt/`
- **Description**: Transformer architecture with dynamic depth gating (skip layers based on input complexity)
- **Status**: Has main.py (3,626 bytes). Most files generated in a single run so far!
- **Errors**: Cross-file import mismatches, some files importing names that don't exist in target modules
- **Fix applied**: Added cross-file import validation (AST-based static analysis)
- **What we learned**: More files = more cross-file coordination needed. Built interface contract system.

---

### Pass 14: Developmental Surprise-Driven Layer Allocation (DSLA)
- **Date**: 2026-02-25 01:34
- **Files**: 5 Python files, 1,471 lines ⭐ *First 1000+ line project!*
- **Folder**: `pass-14-developmental-surprise-driven-layer-allocation-dsla/`
- **Description**: Neural network that grows layers based on prediction surprise (developmental AI)
- **Status**: Has main.py (11,100 bytes). Major quality jump!
- **Errors**: PLACEHOLDER_INIT: `model = nn.Module()` placeholder instead of real model class
- **Fix applied**: Added PLACEHOLDER_INIT detection (AST regex + code_review_agent bug type)
- **What we learned**: LLMs use placeholders when unsure about implementation details

---

### Pass 15: Uncertainty-Aware Prediction Surprise (UPS)
- **Date**: 2026-02-25 03:20
- **Files**: 8 Python files, 3,644 lines ⭐ *Biggest project yet!*
- **Folder**: `pass-15-uncertainty-aware-prediction-surprise-ups/`
- **Description**: Prediction system with uncertainty quantification and surprise-based learning
- **Status**: Has main.py (15,406 bytes). 3,644 lines across 8 files!
- **Errors**: Some cross-file API mismatches between module interfaces
- **Fix applied**: Interface contract system (CONTRACTS.json generated before code)
- **What we learned**: Interface contracts significantly reduce cross-file bugs

---

### Pass 16: Surprise-Driven Adaptive Growth (SDAG)
- **Date**: 2026-02-25 11:10
- **Files**: 5 Python files, 1,873 lines
- **Folder**: `pass-16-surprise-driven-adaptive-growth-sdag/`
- **Description**: Adaptive neural network growth driven by prediction surprise
- **Status**: Has main.py (23,235 bytes — massive single file!)
- **Errors**: main.py too large (monolithic), should be split across modules
- **What we learned**: Need to enforce reasonable file size limits

---

### Pass 17: Surprise-Driven Adaptive Layer Expansion (SDALE)
- **Date**: 2026-02-25 14:51
- **Files**: 4 Python files, 1,918 lines
- **Folder**: `pass-17-surprise-driven-adaptive-layer-expansion-sdale/`
- **Description**: Layer expansion in neural networks based on surprise metrics
- **Status**: Has main.py (14,853 bytes)
- **Errors**: Self-eval scored 8.0/10 — significant improvement. Some minor issues.
- **What we learned**: Pipeline self-evaluation working, quality improving

---

### Pass 18: Joint Aspect-Sentiment LSTM-Transformer Encoder
- **Date**: 2026-02-25 19:14
- **Files**: 5 Python files, 1,005 lines
- **Folder**: `pass-18-joint-aspect-sentiment-lstm-transformer-encoder/`
- **Description**: Sentiment analysis with joint aspect extraction using LSTM + Transformer hybrid
- **Status**: Has main.py (12,416 bytes). Self-eval: 8.0/10 approved.
- **Errors**: `model = nn.Module()` placeholder detected and fixed by PLACEHOLDER_INIT check
- **Fix applied**: Static AST check catches `nn.Module()` assignments
- **What we learned**: PLACEHOLDER_INIT detection working in production

---

### Pass 19: Capability-Aware Palette Selector
- **Date**: 2026-02-25 20:39
- **Files**: 5 Python files, 1,991 lines
- **Folder**: `pass-19-capability-aware-palette-selector/`
- **Description**: Color palette selection system that adapts to device capabilities
- **Status**: Has main.py (8,734 bytes). First run of this idea.
- **Errors**: Same pipeline run as Pass 20 (CLI Todo App) — this is the research-named version
- **What we learned**: Pipeline generates both a research name and user-facing name

---

### Pass 20: CLI Todo App ⭐ *First user-prompted project!*
- **Date**: 2026-02-25 20:39
- **Files**: 5 Python files, 1,966 lines
- **Folder**: `pass-20-cli_todo_app/`
- **Description**: Full CLI todo application with add/list/complete/delete functionality
- **Status**: Has main.py (7,938 bytes). Required 2 manual fixes.
- **Errors**:
  - API_MISMATCH: main.py called `cli_app.add_task()` but class only had `add_todo()`
  - API_MISMATCH: cli_handler.py used `t.id` (dot notation) on dict objects
- **Fix applied**: Added bug types #13-15 (API_MISMATCH, SELF_METHOD_MISSING, UNINITIALIZED_ATTR) to code_review_agent. Added static AST validators for cross-file method calls.
- **What we learned**: Cross-file method name mismatches are the #1 runtime bug category. Need pre-generation interface contracts.

---

### Pass 21: Atomic PBKDF2 Key Rotation
- **Date**: 2026-02-25 23:47
- **Files**: 4 Python files, 1,717 lines
- **Folder**: `pass-21-atomic-pbkdf2-key-rotation-with-versioned-metadata-and-incremental-reencryption/`
- **Description**: Cryptographic key rotation with PBKDF2, versioned metadata, incremental re-encryption
- **Status**: Has main.py (25,536 bytes). Research-named version of password manager.
- **Errors**: UNINITIALIZED_ATTR: `self._metadata` used before initialization in `__init__`
- **What we learned**: Paired with Pass 22 (same run, different naming)

---

### Pass 22: Local Password Manager ⭐ *ZERO manual fixes needed!*
- **Date**: 2026-02-25 23:47
- **Files**: 11 Python files, 3,325 lines
- **Folder**: `pass-22-build_a_local_password_manager/`
- **Description**: Full local password manager with encryption, master password, CRUD operations
- **Status**: Has main.py (25,882 bytes). **Zero manual fixes needed** — a major milestone!
- **Errors**: All bugs caught and fixed by pipeline automatically
- **Fix applied**: Code Review Agent + static validators caught all issues pre-publish
- **What we learned**: Pipeline can produce working code without human intervention. Proved that bug type additions (Passes 13-21) are effective.

---

### Pass 23: Separated-Key AEAD Vault
- **Date**: 2026-02-26 09:12
- **Files**: 9 Python files, 2,659 lines
- **Folder**: `pass-23-separated-key-aead-vault/`
- **Description**: AEAD encryption vault with separated key management
- **Status**: Has main.py (25,026 bytes)
- **Errors**: Minor issues auto-fixed by pipeline
- **What we learned**: Encryption/security projects generate consistently now

---

### Pass 24: Terminal Abstraction Layer with Event-Driven Architecture
- **Date**: 2026-02-26 15:42
- **Files**: 8 Python files, 638 lines
- **Folder**: `pass-24-terminal-abstraction-layer-with-event-driven-architecture/`
- **Description**: WebSocket chat server (research-named version). First attempt.
- **Status**: Has main.py (3,151 bytes). Short files — pipeline stuck on rate-limited free models.
- **Errors**: 3B models (trinity-mini, nemotron-nano) produced truncated/garbled code. Pipeline stuck for hours cycling through dead models returning 429s.
- **Fix applied**: Removed 3B slop models from powerful/balanced/reasoning profiles. Moved paid models up in fallback order.
- **What we learned**: Model quality matters enormously. Tiny 3B models produce unusable code for complex projects.

---

### Pass 25: Multi-Room Real-Time Chat (Attempt 2)
- **Date**: 2026-02-26 15:42
- **Files**: 9 Python files, 694 lines
- **Folder**: `pass-25-build_a_multi-room_real-time_c/`
- **Description**: Same WebSocket chat project, re-run. Still using bad model profiles.
- **Status**: Has main.py (3,151 bytes). client.py was 1 line of English prose, server.py was 0 lines.
- **Errors**: code_fixing_node had NO validation after extracting code from LLM response. When extraction failed, raw English prose ("This code fixes...") was saved as "fixed" Python code.
- **Fix applied**: Added post-extraction validation in code_fixing_node: rejects empty, prose (no Python keywords), syntax-broken responses. Keeps original code on bad response.
- **What we learned**: Must validate LLM responses before accepting them as code. "Garbage in" from bad extraction = garbage out.

---

### Pass 26: Hybrid JWT-E2EE WebSocket Security Framework ⭐ *Shadow file bug!*
- **Date**: 2026-02-26 16:55
- **Files**: 9 Python files, 1,429 lines
- **Folder**: `pass-26-hybrid-jwte2ee-websocket-security-framework/`
- **Description**: WebSocket chat with JWT auth. All 9 files pass syntax (56-307 lines each).
- **Status**: Has main.py (4,110 bytes).
- **Errors**: `jwt.py` shadow file — pipeline generated a file named `jwt.py` which shadows the PyJWT package (`import jwt` imports the local file instead of pip package, causing circular import crash)
- **Fix applied**: Added `jwt`, `bcrypt`, `websockets`, `websocket`, `cryptography`, `yaml`, `toml`, `dotenv`, `paramiko`, `fabric` to both shadow file blocklists in nodes.py
- **What we learned**: Shadow files are a critical bug class. Need to block ALL common package names from being used as filenames.

---

### Pass 27: Hybrid Connection Pooling with Adaptive Resource Allocation ⭐ *Latest run*
- **Date**: 2026-02-26 17:34
- **Files**: 8 Python files, 2,018 lines
- **Folder**: `pass-27-hybrid-connection-pooling-with-adaptive-resource-allocation/`
- **Description**: WebSocket multi-room chat with auth, rooms, SQLite persistence, rate limiting. Completed in **30.5 minutes**.
- **Status**: Has main.py (12,728 bytes). All 8 files pass syntax. No shadow files!
- **Errors**: **SQL_SCHEMA_MISMATCH** — `rooms.py` queries `room_participants` table but `database.py` creates `room_users` table. Runtime crash: `sqlite3.OperationalError: no such table: room_participants`
- **Fix needed**: Pipeline needs SQL table name cross-validation (check that all table names in queries match CREATE TABLE statements)
- **What we learned**: Interface contracts cover Python APIs but not SQL schema. Need to extend cross-file validation to SQL table/column names.

---

## Error Categories Discovered & Fixed

| # | Bug Type | First Seen | Fixed In | Description |
|---|----------|------------|----------|-------------|
| 1 | **NO_ENTRY_POINT** | Pass 1 | Pass 8 | No main.py generated |
| 2 | **TRUNCATED** | Pass 9 | Pass 9 | File ends mid-function, cut off by LLM |
| 3 | **MISSING_ENTRY_POINT** | Pass 9 | Pass 9 | main.py exists but no `if __name__ == '__main__':` |
| 4 | **DEAD_LOGIC** | Pass 10 | Pass 10 | Code is syntactically valid but logically wrong |
| 5 | **STUB_BODY** | Pass 12 | Pass 12 | Function body is just `pass` or `NotImplementedError` |
| 6 | **MISSING_EXPORT** | Pass 13 | Pass 13 | Import from module where name isn't defined |
| 7 | **CIRCULAR_IMPORT** | Pass 13 | Pass 13 | File A imports B, B imports A |
| 8 | **WRONG_CALL** | Pass 13 | Pass 13 | Calling method that doesn't exist on class |
| 9 | **PLACEHOLDER_INIT** | Pass 14 | Pass 14 | `model = nn.Module()` instead of real class |
| 10 | **API_MISMATCH** | Pass 20 | Pass 20 | Cross-file method name disagreement |
| 11 | **SELF_METHOD_MISSING** | Pass 20 | Pass 20 | `self.method()` called but method not in class |
| 12 | **UNINITIALIZED_ATTR** | Pass 21 | Pass 21 | `self.x` used before `__init__` sets it |
| 13 | **SILENT_MAIN** | Pass 9 | Pass 9 | Entry point runs but produces zero output |
| 14 | **SHADOW_FILE** | Pass 26 | Pass 26 | Generated file shadows a pip package name |
| 15 | **PROSE_AS_CODE** | Pass 25 | Pass 25 | LLM response is English text, not Python |
| 16 | **SQL_SCHEMA_MISMATCH** | Pass 27 | **NOT FIXED** | SQL table names disagree across files |

---

## Key Improvements Made

### Code Generation
1. **Interface Contracts** (Pass 13+): Generate CONTRACTS.json with class names, method signatures before code
2. **Code Review Agent** (Pass 13+): Dedicated LLM review node checks 15+ bug types
3. **Static AST Validators**: Cross-file import check, self-method check, uninit attr check
4. **Shadow File Detection**: Block 40+ common package names from being used as filenames
5. **Post-Extraction Validation**: Reject prose/empty/broken LLM responses in fix loop

### Pipeline Speed
1. **Model Profile Curation** (Pass 24+): Removed 3B slop models, kept only 70B+ free + paid fallback
2. **Fix Loop Optimization**: Skip code_review_agent re-run after fixing (saves 30-60 min per cycle)
3. **Reduced Iterations**: max_fix_attempts 3→2, MAX_SELF_EVAL 3→1
4. **Result**: Pipeline time from **hours → ~30 minutes**

### Quality Metrics
1. **Lines of code**: 261 (Pass 8) → 2,018 (Pass 27) — **7.7x improvement**
2. **File count**: 2-3 files → 8-11 files — **structured multi-module projects**
3. **Syntax validity**: Partial → 100% of files
4. **Manual fixes**: Required (Pass 20) → Zero needed (Pass 22)

---

## Progression Chart

```
Lines of Code per Pass:
Pass  1: ████████ 712
Pass  2: █████ 452
Pass  3: █████ 465
Pass  4: ███████ 658
Pass  5: ████ 357
Pass  6: ████ 397
Pass  7: ████ 344
Pass  8: ███ 261
Pass  9: ████████ 701
Pass 10: ████ 328
Pass 11: █████ 465
Pass 12: █████ 453
Pass 13: █████████ 818
Pass 14: ████████████████ 1471     ← First 1000+ line project
Pass 15: █████████████████████████████████████████ 3644   ← Biggest
Pass 16: ████████████████████ 1873
Pass 17: ████████████████████ 1918
Pass 18: ███████████ 1005
Pass 19: █████████████████████ 1991
Pass 20: █████████████████████ 1966
Pass 21: ██████████████████ 1717
Pass 22: █████████████████████████████████████ 3325
Pass 23: ████████████████████████████ 2659
Pass 24: ███████ 638               ← Bad models (3B slop)
Pass 25: ████████ 694              ← Prose-as-code bug
Pass 26: ███████████████ 1429      ← Shadow file crash
Pass 27: █████████████████████ 2018 ← SQL mismatch
```

---

## What Still Needs to Be Done

1. **SQL Schema Cross-Validation** — Pass 27 showed that SQL table names can disagree across files. Need to extract table names from CREATE TABLE and validate all queries reference existing tables.
2. **Runtime Execution Testing** — Pipeline validates syntax but doesn't always catch runtime crashes. Need more robust sandbox execution testing.
3. **Multi-Language Support** — Currently Python only. Rust, Go, TypeScript planned.
4. **Test Generation** — Auto-generate pytest tests for each function.
5. **Performance Profiling** — Time each pipeline node, optimize bottlenecks.

---

## Repository Structure

```
auto-git-runs/
├── README.md                          ← This file
├── pass-01-test_run/                  ← First ever run
├── pass-02-quantum-inspired.../       ← Research project
├── ...
├── pass-20-cli_todo_app/              ← First user-prompted project
├── pass-22-build_a_local.../          ← ZERO manual fixes milestone
├── pass-27-hybrid-connection.../      ← Latest (30 min, 2018 lines)
└── _run_metadata.json                 ← Machine-readable run data
```

Each pass folder contains the **exact, unedited output** from the pipeline — source files, README, RESEARCH_REPORT.md, and requirements.txt as generated.

---

## How to Run a Pass

```bash
cd pass-XX-name/
pip install -r requirements.txt  # if present
python main.py                   # if main.py exists
```

> **Note**: Earlier passes (1-7) don't have main.py. Later passes may have runtime bugs documented above.

---

## About Auto-GIT

Auto-GIT is an open-source autonomous code generation pipeline. Source code: [github.com/Parswanadh/auto-git](https://github.com/Parswanadh/auto-git)

**Pipeline**: Research (arXiv + web) → Problem Extraction → Multi-Agent Debate (3 AI experts) → Solution Selection → Code Generation → Code Review → Validation → Auto-Fix → Self-Evaluation → GitHub Publishing

**Built with**: LangGraph, Ollama, OpenRouter, Groq, Python
