//! Interactive chat REPL (eager Candle load or hybrid io_uring prefetch).

use std::io::{self, Write};
use std::path::PathBuf;

use console::style;
use rustyline::error::ReadlineError;
use rustyline::DefaultEditor;
use tokenizers::Tokenizer;

use crate::adapter::AdapterSet;
use crate::agent;
use crate::catalog::ModelEntry;
use crate::commands::run::{resolve_adapter, resolve_adapter_name};
use crate::device::ComputeContext;
use crate::engine::{Engine, GenerateOutcome};
use crate::error::{AppError, Result};
use crate::hybrid::{HybridConfig, HybridEngine};
use crate::knowledge::{
    inject_knowledge, needs_knowledge, spawn_search_job, KnowledgeInjectOpts, KnowledgeStore,
};
use crate::project_map::{synthesize_context, ProjectContextOpts, ProjectMapReader};
use crate::store::{InstalledModel, LocalStore};
use crate::user_adapt::append_turn;

enum Backend {
    Eager(Engine),
    Hybrid(HybridEngine),
}

impl Backend {
    fn device_name(&self) -> &str {
        match self {
            Self::Eager(e) => e.device_name(),
            Self::Hybrid(e) => e.device_name(),
        }
    }

    fn architecture(&self) -> &str {
        match self {
            Self::Eager(e) => e.architecture(),
            Self::Hybrid(e) => e.architecture(),
        }
    }

    fn reset_state(&mut self) {
        match self {
            Self::Eager(e) => {
                let _ = e.reset_state();
            }
            Self::Hybrid(e) => e.reset_state(),
        }
    }

    fn generate(
        &mut self,
        tokenizer: &Tokenizer,
        prompt: &str,
        max_tokens: usize,
        temperature: f64,
        on_token: impl FnMut(&str) -> Result<()>,
    ) -> Result<GenerateOutcome> {
        match self {
            Self::Eager(e) => e.generate(tokenizer, prompt, max_tokens, temperature, on_token),
            Self::Hybrid(e) => e.generate(tokenizer, prompt, max_tokens, temperature, on_token),
        }
    }

    fn io_hint(&self) -> Option<f64> {
        match self {
            Self::Hybrid(e) => Some(e.io_compute_ratio()),
            Self::Eager(_) => None,
        }
    }

    fn set_expert_hints(&mut self, hints: Vec<usize>) {
        if let Self::Hybrid(e) = self {
            e.set_expert_prefetch_hints(hints);
        }
    }
}

/// Optional Phase 7 / 8 session context (knowledge, project-map, logging).
pub struct SessionExtras {
    pub knowledge: Option<KnowledgeStore>,
    pub inject_knowledge: bool,
    pub project_map: Option<ProjectMapReader>,
    pub log_turns: bool,
    pub model_name: String,
}

impl Default for SessionExtras {
    fn default() -> Self {
        Self {
            knowledge: None,
            inject_knowledge: false,
            project_map: None,
            log_turns: true,
            model_name: String::new(),
        }
    }
}

pub struct ChatSession {
    backend: Backend,
    tokenizer: Tokenizer,
    entry: ModelEntry,
    history: Vec<(String, String)>,
    /// Requested answer budget (`--max-tokens`); see [`Self::answer_token_budget`].
    max_tokens: usize,
    temperature: f64,
    extras: SessionExtras,
    knowledge_dir: Option<PathBuf>,
    pending_search: Option<crate::knowledge::SearchJobHandle>,
}

/// Floor so short / measurement-style `--max-tokens` still get a real reply.
const ANSWER_TOKEN_FLOOR: usize = 2048;
/// Hard safety ceiling for one assistant turn (until EOS or this many new tokens).
const ANSWER_TOKEN_CEIL: usize = 8192;

impl ChatSession {
    pub fn load_with_config(
        installed: &InstalledModel,
        entry: ModelEntry,
        hybrid: bool,
        cfg: HybridConfig,
        pack_cache: &std::path::Path,
        adapter: Option<AdapterSet>,
        mut extras: SessionExtras,
        compute: ComputeContext,
        max_tokens: usize,
    ) -> Result<Self> {
        if adapter.is_some() && !hybrid {
            return Err(AppError::msg(
                "--adapter requires hybrid inference (internal: hybrid flag was false)",
            ));
        }

        let adapter_label = adapter
            .as_ref()
            .map(|a| format!("+adapter:{}", a.name()))
            .unwrap_or_default();

        eprintln!(
            "{} loading {} ({}{}) …",
            style("·").cyan(),
            style(&entry.name).bold(),
            if hybrid {
                "hybrid pack+io_uring"
            } else {
                "eager"
            },
            adapter_label
        );

        let backend = if hybrid {
            Backend::Hybrid(HybridEngine::load_with_config(
                &installed.model_path,
                cfg,
                pack_cache,
                adapter,
                compute,
            )?)
        } else {
            Backend::Eager(Engine::load(&installed.model_path, compute)?)
        };

        let tokenizer = Tokenizer::from_file(&installed.tokenizer_path)
            .map_err(|e| AppError::msg(format!("tokenizer load: {e}")))?;

        eprintln!(
            "{} ready on {} ({})",
            style("✓").green(),
            backend.device_name(),
            backend.architecture()
        );

        extras.model_name = entry.name.clone();
        let knowledge_dir = extras.knowledge.as_ref().map(|k| k.dir().to_path_buf());

        let max_tokens = max_tokens.max(1);
        if max_tokens < ANSWER_TOKEN_FLOOR {
            eprintln!(
                "{} --max-tokens={max_tokens} raised to {ANSWER_TOKEN_FLOOR} \
                 (complete-answer floor; end-of-turn ends the reply earlier)",
                style("·").cyan()
            );
        }

        Ok(Self {
            backend,
            tokenizer,
            entry,
            history: Vec::new(),
            max_tokens,
            temperature: 0.7,
            extras,
            knowledge_dir,
            pending_search: None,
        })
    }

    /// Phase 3 agent REPL: first user turn → router (exclusive RAM) → drop → main.
    pub fn run_agent_repl(
        store: &LocalStore,
        installed: &InstalledModel,
        entry: ModelEntry,
        cfg: HybridConfig,
        pack_cache: &std::path::Path,
        _force_hybrid: bool,
        explicit_adapter: Option<String>,
        agent_model: String,
        no_user_profile: bool,
        extras: SessionExtras,
        compute: ComputeContext,
        max_tokens: usize,
    ) -> Result<()> {
        println!(
            "{} {} — agent mode (`{}` router, exclusive RAM) — `/bye` exit",
            style(">>>").cyan().bold(),
            style(&entry.display).bold(),
            agent_model
        );

        let mut rl = DefaultEditor::new()
            .map_err(|e| AppError::msg(format!("readline init: {e}")))?;

        // Wait for the first real user turn before loading anything heavy.
        let first_user = loop {
            let line = match rl.readline(">>> ") {
                Ok(l) => l,
                Err(ReadlineError::Interrupted) => {
                    println!("{}", style("(Ctrl-C — type /bye to exit)").dim());
                    continue;
                }
                Err(ReadlineError::Eof) => {
                    println!();
                    return Ok(());
                }
                Err(e) => return Err(AppError::msg(format!("readline: {e}"))),
            };
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let _ = rl.add_history_entry(line);
            match line {
                "/bye" | "/exit" | "/quit" => return Ok(()),
                "/clear" | "/more" => {
                    println!("{}", style("(load the first message first)").dim());
                    continue;
                }
                _ => break line.to_string(),
            }
        };

        let adapters_for_base: Vec<_> = store
            .list_adapters()?
            .into_iter()
            .filter(|a| a.base_model == entry.name)
            .collect();

        // Router occupies RAM alone; classify_intent drops it before return.
        let decision = agent::classify_intent(store, &first_user, &adapters_for_base, &agent_model)?;

        if explicit_adapter.is_none() {
            if let Some(a) = decision.adapter.as_deref() {
                eprintln!(
                    "{} agent selected adapter `{a}` (intent={})",
                    style("·").cyan(),
                    decision.intent
                );
            }
        }

        let adapter_name = resolve_adapter_name(
            store,
            &entry.name,
            explicit_adapter.as_deref(),
            decision.adapter.as_deref(),
            no_user_profile,
        )?;

        let (adapter_set, cfg) = resolve_adapter(store, &entry.name, adapter_name.as_deref(), cfg)?;
        // Agent always prefers hybrid so LoRA + MoE expert hints apply.
        let use_hybrid = true;

        let mut session = Self::load_with_config(
            installed,
            entry,
            use_hybrid,
            cfg,
            pack_cache,
            adapter_set,
            extras,
            compute,
            max_tokens,
        )?;
        session.backend.set_expert_hints(decision.expert_hints);

        // First turn already collected — generate immediately, then normal REPL.
        let (reply, _truncated) = session.generate_turn(&first_user)?;
        session.maybe_log_turn(&first_user, &reply);
        session.history.push((first_user, reply));
        session.run_repl_continue(rl)?;
        Ok(())
    }

    #[allow(dead_code)]
    pub fn set_expert_hints(&mut self, hints: Vec<usize>) {
        self.backend.set_expert_hints(hints);
    }

    pub fn run_repl(&mut self) -> Result<()> {
        println!(
            "{} {} — `/bye` exit, `/clear` reset, `/more` if a reply hit the {}-token ceiling",
            style(">>>").cyan().bold(),
            style(&self.entry.display).bold(),
            self.answer_token_budget()
        );

        let rl = DefaultEditor::new().map_err(|e| AppError::msg(format!("readline init: {e}")))?;
        self.run_repl_continue(rl)
    }

    fn run_repl_continue(&mut self, mut rl: DefaultEditor) -> Result<()> {
        let mut last_user: Option<String> = self.history.last().map(|(u, _)| u.clone());

        loop {
            let line = match rl.readline(">>> ") {
                Ok(l) => l,
                Err(ReadlineError::Interrupted) => {
                    println!("{}", style("(Ctrl-C — type /bye to exit)").dim());
                    continue;
                }
                Err(ReadlineError::Eof) => {
                    println!();
                    break;
                }
                Err(e) => return Err(AppError::msg(format!("readline: {e}"))),
            };
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let _ = rl.add_history_entry(line);
            match line {
                "/bye" | "/exit" | "/quit" => break,
                "/clear" => {
                    self.history.clear();
                    last_user = None;
                    self.backend.reset_state();
                    println!("{}", style("(history cleared)").dim());
                    continue;
                }
                "/more" => {
                    if last_user.is_some() && self.history.last().is_some() {
                        let (more, truncated) = self.generate_more()?;
                        if more.is_empty() && !truncated {
                            println!("{}", style("(already complete)").dim());
                        }
                    } else {
                        println!("{}", style("(nothing to continue)").dim());
                    }
                    continue;
                }
                _ => {}
            }

            self.maybe_spawn_knowledge_job(line);

            last_user = Some(line.to_string());
            let (reply, _truncated) = self.generate_turn(line)?;
            self.maybe_log_turn(line, &reply);
            self.history.push((line.to_string(), reply));
            if let Some(r) = self.backend.io_hint() {
                if r > 1.5 {
                    eprintln!(
                        "{}",
                        style(format!(
                            "(hint: I/O wait/compute≈{r:.1} — try --hot-layers N or --ram-mib 6144)"
                        ))
                        .dim()
                    );
                }
            }
        }
        Ok(())
    }

    fn maybe_spawn_knowledge_job(&mut self, user: &str) {
        let Some((gap, query)) = needs_knowledge(user) else {
            return;
        };
        let Some(dir) = self.knowledge_dir.clone() else {
            return;
        };
        // Avoid stacking jobs; join a finished handle so results / errors surface.
        if let Some(h) = self.pending_search.take() {
            let st = h.status();
            if !st.done {
                self.pending_search = Some(h);
                return;
            }
            match h.join() {
                Ok(n) => {
                    if n > 0 {
                        eprintln!(
                            "{} background search `{}` added {} chunk(s)",
                            style("·").cyan(),
                            st.query,
                            n
                        );
                    }
                }
                Err(e) => {
                    eprintln!(
                        "{} background search `{}` failed: {e}",
                        style("·").cyan(),
                        st.query
                    );
                }
            }
        }
        eprintln!(
            "{} knowledge gap ({gap:?}) — background search: {query}",
            style("·").cyan()
        );
        self.pending_search = Some(spawn_search_job(dir, query, vec!["auto".into()]));
    }

    fn maybe_log_turn(&self, user: &str, assistant: &str) {
        if !self.extras.log_turns {
            return;
        }
        if let Ok(store) = LocalStore::open() {
            let _ = append_turn(&store, &self.extras.model_name, user, assistant, None);
        }
    }

    fn enrich_user(&mut self, user: &str) -> Result<String> {
        let mut body = user.to_string();

        if self.extras.inject_knowledge {
            if let Some(ref kstore) = self.extras.knowledge {
                let (enriched, chunks) =
                    inject_knowledge(kstore, &body, &KnowledgeInjectOpts::default())?;
                if !chunks.is_empty() {
                    eprintln!(
                        "{} injected {} knowledge chunk(s)",
                        style("·").cyan(),
                        chunks.len()
                    );
                    body = enriched;
                }
            }
        }

        if let Some(ref mut pm) = self.extras.project_map {
            let ctx = synthesize_context(pm, user, &ProjectContextOpts::default())?;
            if !ctx.is_empty() {
                eprintln!("{} injected project-map overview", style("·").cyan());
                let mut enriched = String::new();
                enriched.push_str("[Project structure]\n");
                enriched.push_str(&ctx);
                enriched.push_str("\n\n[User]\n");
                enriched.push_str(&body);
                body = enriched;
            }
        }

        Ok(body)
    }

    /// Effective new-token budget for one complete answer (until end-of-turn).
    /// Floors tiny `--max-tokens` so measurement-style caps cannot truncate mid-reply.
    fn answer_token_budget(&self) -> usize {
        self.max_tokens
            .max(ANSWER_TOKEN_FLOOR)
            .min(ANSWER_TOKEN_CEIL)
            .max(1)
    }

    /// Generate a new assistant reply for `user`. Continues until EOS or the answer budget.
    /// Returns (text, hit_safety_ceiling_without_eos).
    fn generate_turn(&mut self, user: &str) -> Result<(String, bool)> {
        let enriched = self.enrich_user(user)?;
        let prompt = self.entry.format_prompt(&enriched, &self.history);
        let budget = self.answer_token_budget();
        let outcome = self.stream_generate(&prompt, budget)?;
        let truncated = !outcome.hit_eos && outcome.tokens_generated >= budget;
        if truncated {
            self.print_truncated_hint();
        }
        Ok((outcome.text.trim().to_string(), truncated))
    }

    /// Continue the last assistant turn (`/more`) up to another full answer budget.
    fn generate_more(&mut self) -> Result<(String, bool)> {
        let Some((user, partial)) = self.history.last().cloned() else {
            return Ok((String::new(), false));
        };
        let prior: Vec<(String, String)> = self.history[..self.history.len().saturating_sub(1)]
            .to_vec();
        let enriched = self.enrich_user(&user)?;
        let prompt = self
            .entry
            .format_prompt_continue(&enriched, &prior, &partial);
        let budget = self.answer_token_budget();
        let outcome = self.stream_generate(&prompt, budget)?;
        let piece = outcome.text;
        let truncated = !outcome.hit_eos && outcome.tokens_generated >= budget;
        if let Some(last) = self.history.last_mut() {
            last.1.push_str(&piece);
        }
        if truncated {
            self.print_truncated_hint();
        }
        Ok((piece.trim().to_string(), truncated))
    }

    fn print_truncated_hint(&self) {
        println!(
            "{}",
            style(format!(
                "(reply reached the {}-token ceiling without end-of-turn — type /more to continue)",
                self.answer_token_budget()
            ))
            .dim()
        );
    }

    /// No explicit reset: hybrid reuses the K/V of the unchanged prompt prefix,
    /// eager restarts its cache at position 0 on every generate.
    fn stream_generate(&mut self, prompt: &str, max_tokens: usize) -> Result<GenerateOutcome> {
        let mut stdout = io::stdout();
        eprintln!(
            "{} generating (answer streams below; end-of-turn ends the reply) …",
            style("·").cyan()
        );

        let gemma4 = matches!(self.entry.prompt_style, crate::catalog::PromptStyle::Gemma4);
        let mut filter = StreamChannelFilter::new(gemma4);
        let mut visible = String::new();
        let mut showed_prompt = false;

        let outcome = self.backend.generate(
            &self.tokenizer,
            prompt,
            max_tokens,
            self.temperature,
            |token| {
                let pieces = filter.push(token);
                for p in pieces {
                    if p.is_empty() {
                        continue;
                    }
                    if !showed_prompt {
                        print!("{}", style(">>> ").green().bold());
                        showed_prompt = true;
                    }
                    print!("{p}");
                    let _ = stdout.flush();
                    visible.push_str(&p);
                }
                Ok(())
            },
        )?;

        let tail = filter.finish();
        if !tail.is_empty() {
            if !showed_prompt {
                print!("{}", style(">>> ").green().bold());
            }
            print!("{tail}");
            let _ = stdout.flush();
            visible.push_str(&tail);
        }

        // Close the answer line before stderr bench (otherwise TTY splices them).
        println!();
        let _ = stdout.flush();
        for line in &outcome.bench_lines {
            eprintln!("{line}");
        }

        Ok(GenerateOutcome {
            text: visible,
            hit_eos: outcome.hit_eos,
            tokens_generated: outcome.tokens_generated,
            bench_lines: outcome.bench_lines,
        })
    }
}

/// Filters Gemma 4 thought-channel leakage from streamed tokens.
/// Hides `<|channel>…<channel|>` and a leading bare `thought` (special tokens skipped).
struct StreamChannelFilter {
    enabled: bool,
    /// Accumulator for detecting markers that span token boundaries.
    buf: String,
    /// True after we have emitted at least one visible answer character.
    started_answer: bool,
    /// Inside `<|channel>…<channel|>`.
    in_channel: bool,
}

impl StreamChannelFilter {
    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            buf: String::new(),
            started_answer: false,
            in_channel: false,
        }
    }

    fn push(&mut self, token: &str) -> Vec<String> {
        if !self.enabled {
            return vec![token.to_string()];
        }
        self.buf.push_str(token);
        let mut out = Vec::new();
        loop {
            if self.in_channel {
                if let Some(end) = self.buf.find("<channel|>") {
                    let after = end + "<channel|>".len();
                    self.buf = self.buf[after..].to_string();
                    self.in_channel = false;
                    continue;
                }
                // Keep a short tail in case the closer is split across tokens.
                if self.buf.len() > 32 {
                    let keep = 16;
                    self.buf = self.buf[self.buf.len() - keep..].to_string();
                }
                break;
            }
            if let Some(start) = self.buf.find("<|channel>") {
                let visible = self.buf[..start].to_string();
                if !visible.is_empty() {
                    if let Some(v) = self.emit_visible(&visible) {
                        out.push(v);
                    }
                }
                self.buf = self.buf[start + "<|channel>".len()..].to_string();
                self.in_channel = true;
                continue;
            }
            // Hold back a prefix that might become `<|channel>` or leading `thought`.
            let hold = if !self.started_answer {
                // Hold enough for "thought" or partial "<|channel>".
                12usize
            } else if self.buf.ends_with('<')
                || self.buf.ends_with("<|")
                || self.buf.ends_with("<|c")
                || self.buf.ends_with("<|ch")
                || self.buf.ends_with("<|cha")
                || self.buf.ends_with("<|chan")
                || self.buf.ends_with("<|chann")
                || self.buf.ends_with("<|channe")
                || self.buf.ends_with("<|channel")
            {
                self.buf.len()
            } else {
                0
            };
            if self.buf.len() <= hold {
                break;
            }
            let split = self.buf.len() - hold;
            let chunk = self.buf[..split].to_string();
            self.buf = self.buf[split..].to_string();
            if let Some(v) = self.emit_visible(&chunk) {
                out.push(v);
            }
        }
        out
    }

    fn emit_visible(&mut self, s: &str) -> Option<String> {
        let mut t = s;
        if !self.started_answer {
            let trimmed = t.trim_start_matches(['\r', '\n', ' ', '\t']);
            if let Some(rest) = trimmed.strip_prefix("thought") {
                t = rest.trim_start_matches(['\r', '\n', ' ', '\t']);
                if t.is_empty() {
                    return None;
                }
            } else if trimmed.is_empty() {
                return None;
            } else {
                t = trimmed;
            }
            self.started_answer = true;
        }
        if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        }
    }

    fn finish(&mut self) -> String {
        if !self.enabled {
            return String::new();
        }
        if self.in_channel {
            self.buf.clear();
            return String::new();
        }
        let rest = std::mem::take(&mut self.buf);
        self.emit_visible(&rest).unwrap_or_default()
    }
}
