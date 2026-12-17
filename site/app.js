(() => {
  "use strict";

  const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* -----------------------------------------------------------------------
   * 1. Mobile Navigation Toggle
   * ----------------------------------------------------------------------- */
  const navToggle = document.getElementById("navToggle");
  const primaryNav = document.getElementById("primaryNav");

  if (navToggle && primaryNav) {
    navToggle.addEventListener("click", () => {
      const open = primaryNav.classList.toggle("is-open");
      navToggle.setAttribute("aria-expanded", String(open));
    });

    primaryNav.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => {
        primaryNav.classList.remove("is-open");
        navToggle.setAttribute("aria-expanded", "false");
      });
    });
  }

  /* -----------------------------------------------------------------------
   * 2. Mouse-Tracking Radial Spotlight Hover Effect
   * ----------------------------------------------------------------------- */
  const spotlightCards = document.querySelectorAll(".spotlight-card");
  spotlightCards.forEach((card) => {
    card.addEventListener("pointermove", (event) => {
      const rect = card.getBoundingClientRect();
      card.style.setProperty("--mouse-x", `${event.clientX - rect.left}px`);
      card.style.setProperty("--mouse-y", `${event.clientY - rect.top}px`);
    });
  });

  /* -----------------------------------------------------------------------
   * 3. 60fps Neural Synapse Canvas
   * ----------------------------------------------------------------------- */
  function initNeuralCanvas() {
    const canvas = document.getElementById("neuralCanvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let width = 0;
    let height = 0;
    let nodes = [];
    let pulses = [];
    let rafId = null;
    const pointer = { x: -9999, y: -9999, active: false };

    const palette = ["#38BDF8", "#818CF8", "#34D399"];

    function resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      width = rect.width || window.innerWidth;
      height = rect.height || 580;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const targetCount = Math.max(24, Math.min(54, Math.floor((width * height) / 18500)));
      nodes = Array.from({ length: targetCount }, (_, i) => ({
        x: Math.random() * width,
        y: Math.random() * height,
        vx: (Math.random() - 0.5) * 0.38,
        vy: (Math.random() - 0.5) * 0.38,
        r: 1.6 + Math.random() * 1.9,
        color: palette[i % palette.length],
      }));
      pulses = [];
    }

    function spawnPulse(a, b) {
      if (pulses.length > 26) return;
      pulses.push({
        ax: a.x,
        ay: a.y,
        bx: b.x,
        by: b.y,
        t: 0,
        speed: 0.018 + Math.random() * 0.016,
        color: Math.random() > 0.45 ? "#38BDF8" : "#34D399",
      });
    }

    function renderFrame(animate) {
      ctx.clearRect(0, 0, width, height);
      const maxDist = 148;

      if (animate) {
        for (const node of nodes) {
          if (pointer.active) {
            const dx = pointer.x - node.x;
            const dy = pointer.y - node.y;
            const dist = Math.hypot(dx, dy);
            if (dist > 12 && dist < 190) {
              node.x += (dx / dist) * 0.28;
              node.y += (dy / dist) * 0.28;
            }
          }
          node.x += node.vx;
          node.y += node.vy;

          if (node.x < 0 || node.x > width) node.vx *= -1;
          if (node.y < 0 || node.y > height) node.vy *= -1;
          node.x = Math.max(0, Math.min(width, node.x));
          node.y = Math.max(0, Math.min(height, node.y));
        }
      }

      for (let i = 0; i < nodes.length; i += 1) {
        const a = nodes[i];
        for (let j = i + 1; j < nodes.length; j += 1) {
          const b = nodes[j];
          const dist = Math.hypot(a.x - b.x, a.y - b.y);
          if (dist < maxDist) {
            const alpha = (1 - dist / maxDist) * 0.24;
            ctx.strokeStyle = `rgba(129, 140, 248, ${alpha.toFixed(3)})`;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();

            if (animate && Math.random() < 0.0018) {
              spawnPulse(a, b);
            }
          }
        }
      }

      if (animate) {
        pulses = pulses.filter((p) => {
          p.t += p.speed;
          if (p.t >= 1) return false;
          const px = p.ax + (p.bx - p.ax) * p.t;
          const py = p.ay + (p.by - p.ay) * p.t;
          ctx.beginPath();
          ctx.arc(px, py, 2.4, 0, Math.PI * 2);
          ctx.fillStyle = p.color;
          ctx.shadowColor = p.color;
          ctx.shadowBlur = 10;
          ctx.fill();
          ctx.shadowBlur = 0;
          return true;
        });
      }

      for (const node of nodes) {
        ctx.beginPath();
        ctx.arc(node.x, node.y, node.r, 0, Math.PI * 2);
        ctx.fillStyle = node.color;
        ctx.globalAlpha = 0.72;
        ctx.fill();
        ctx.globalAlpha = 1;
      }

      if (animate) {
        rafId = window.requestAnimationFrame(() => renderFrame(true));
      }
    }

    const hero = canvas.closest(".hero-section");
    if (hero) {
      hero.addEventListener("pointermove", (e) => {
        const rect = canvas.getBoundingClientRect();
        pointer.x = e.clientX - rect.left;
        pointer.y = e.clientY - rect.top;
        pointer.active = true;
      });
      hero.addEventListener("pointerleave", () => {
        pointer.active = false;
      });
    }

    window.addEventListener("resize", () => {
      resize();
      if (prefersReducedMotion) renderFrame(false);
    });

    resize();
    if (prefersReducedMotion) {
      renderFrame(false);
    } else {
      rafId = window.requestAnimationFrame(() => renderFrame(true));
    }

    window.addEventListener("beforeunload", () => {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
    });
  }

  initNeuralCanvas();

  /* -----------------------------------------------------------------------
   * 4. Clipboard Helper & Install Switcher
   * ----------------------------------------------------------------------- */
  async function copyText(text, button) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const area = document.createElement("textarea");
        area.value = text;
        area.setAttribute("readonly", "");
        area.style.position = "absolute";
        area.style.left = "-9999px";
        document.body.appendChild(area);
        area.select();
        document.execCommand("copy");
        document.body.removeChild(area);
      }
      const label = button.querySelector(".copy-label");
      button.classList.add("is-copied");
      if (label) label.textContent = "Copied!";
      window.setTimeout(() => {
        button.classList.remove("is-copied");
        if (label) label.textContent = "Copy";
      }, 1700);
    } catch {
      const label = button.querySelector(".copy-label");
      if (label) label.textContent = "Press Ctrl+C";
    }
  }

  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("data-copy-target");
      const target = targetId ? document.getElementById(targetId) : null;
      if (target) copyText(target.textContent || "", btn);
    });
  });

  const INSTALL_MODES = {
    embedded: {
      command: 'pip install "cognitive-memory-layer[embedded]"',
      hint: "100%-feature-equivalent single-file SQLite + FTS5 + Cortical Hypergraph via EmbeddedCognitiveMemoryLayer.",
    },
    docker: {
      command: "cp .env.minimal .env && ./docker/up.sh up -d api",
      hint: "Starts PostgreSQL (pgvector), Neo4j Cortical Hypergraph, Redis cache/queue, Alembic migrations & FastAPI API.",
    },
  };

  const installCommandEl = document.getElementById("installCommandText");
  const installHintEl = document.getElementById("installHintText");
  document.querySelectorAll("[data-install-mode]").forEach((tab) => {
    tab.addEventListener("click", () => {
      const mode = tab.getAttribute("data-install-mode");
      const data = INSTALL_MODES[mode];
      if (!data) return;

      document.querySelectorAll("[data-install-mode]").forEach((t) => {
        const active = t === tab;
        t.classList.toggle("is-active", active);
        t.setAttribute("aria-selected", String(active));
      });
      if (installCommandEl) installCommandEl.textContent = data.command;
      if (installHintEl) installHintEl.textContent = data.hint;
    });
  });

  /* -----------------------------------------------------------------------
   * 5. Animated Count-Up KPI Strip
   * ----------------------------------------------------------------------- */
  function formatKpi(val, decimals, suffix, format) {
    const fixed = val.toFixed(decimals);
    if (format === "comma") {
      return Math.round(val).toLocaleString("en-US") + (suffix || "");
    }
    return fixed + (suffix || "");
  }

  function animateKpis() {
    const items = document.querySelectorAll(".kpi-value[data-count-to]");
    if (!items.length) return;

    const runAnimation = () => {
      items.forEach((el) => {
        if (el.dataset.counted === "1") return;
        el.dataset.counted = "1";
        const target = parseFloat(el.dataset.countTo || "0");
        const decimals = parseInt(el.dataset.decimals || "0", 10);
        const suffix = el.dataset.suffix || "";
        const format = el.dataset.format || "";

        if (prefersReducedMotion) {
          el.textContent = formatKpi(target, decimals, suffix, format);
          return;
        }

        const duration = 900;
        const start = performance.now();
        const step = (now) => {
          const progress = Math.min(1, (now - start) / duration);
          const eased = 1 - Math.pow(1 - progress, 3);
          el.textContent = formatKpi(target * eased, decimals, suffix, format);
          if (progress < 1) {
            window.requestAnimationFrame(step);
          } else {
            el.textContent = formatKpi(target, decimals, suffix, format);
          }
        };
        window.requestAnimationFrame(step);
      });
    };

    const strip = document.getElementById("kpiStrip");
    if (!strip || !("IntersectionObserver" in window)) {
      runAnimation();
      return;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          runAnimation();
          observer.disconnect();
        }
      },
      { threshold: 0.25 }
    );
    observer.observe(strip);
  }

  animateKpis();

  /* -----------------------------------------------------------------------
   * 6. Interactive Live <think> Subconscious Stream Simulator
   * ----------------------------------------------------------------------- */
  const SCENARIOS = {
    helios: {
      speedupBadge: "3.6x Faster Grounded Resolution (8.6s vs 31.0s)",
      prompt: 'Prompt: "Write a concise 4-bullet disaster-recovery state snapshot runbook for Project Helios."',
      sub: "Pre-turn vector RAG (max_results=2) sees only Hop 1 (Project Helios → Vault-9). Hop 2 is indexed solely under Vault-9.",
      ragLatency: "31.0s · Missing Hop 2",
      cmlLatency: "8.6s · 3.6x Faster",
      ragVerdict: "Misses Hop 2 constraint; flags encryption & replication as unknown gaps.",
      cmlVerdict: "Boundary cue injected at Token 53 (1.12ms probe); 0 leaks, exact YubiHSM2 + No-S3 output.",
      triggerStatusIdle: "Ready — click Replay Live Trace to probe Vault-9 mid-<think>",
      triggerStatusFired: "Token 53 Boundary Fired · 1.12ms 4-Pathway Probe · Refractory 80 tok",
      pathways: {
        hidden: { score: 0.89, pct: 89 },
        ppr: { score: 0.94, pct: 94 },
        bridge: { score: 0.86, pct: 86 },
        lexical: { score: 0.78, pct: 78 },
      },
      ragChunks: [
        "<think>\n",
        "Let's check retrieved context for Project Helios.\n",
        "We know snapshots write to Vault-9.\n",
        "However, I have no record of snapshot cadence, retention window, RPO/RTO targets, or encryption/at-rest controls.\n",
        "I will flag replication & KMS controls as unknown gaps.\n",
        "</think>\n\n",
        "• Target Store: Route Project Helios snapshots to Vault-9.\n",
        "• Off-site Replication: [GAP — no replication policy in context].\n",
        "• Encryption & KMS: [GAP — key custody mechanism unspecified].\n",
        "• Recovery Check: Verify snapshot integrity prior to restore.",
      ],
      cmlChunks: [
        { text: "<think>\n", trigger: false },
        { text: "Analyzing Project Helios DR constraints. Pre-turn memory links Helios to Vault-9.\n", trigger: false },
        { text: "Checking Vault-9 storage & key custody requirements... ", trigger: false },
        {
          text: "[Recalled: Vault-9 strictly forbids AWS S3 replication and mandates offline YubiHSM2 dual-custody quorum keys stored in Zurich.]",
          trigger: true,
        },
        { text: "\nToken 53 resonance resolved! No AWS S3 replication allowed. Offline YubiHSM2 dual-custody quorum keys stored in Zurich.\n</think>\n\n", trigger: false },
        { text: "• Target Store: Persist Project Helios snapshots exclusively to Vault-9.\n", trigger: false },
        { text: "• Replication Policy: Strictly prohibit AWS S3 cross-region replication.\n", trigger: false },
        { text: "• Key Custody: Require offline YubiHSM2 dual-custody quorum keys stored in Zurich.\n", trigger: false },
        { text: "• Audit Trail: Strip internal recall tags (0 [Recalled: ...] leaks).", trigger: false },
      ],
    },
    alice: {
      speedupBadge: "Forward Preplay (/simulate) Blocked Unsafe Booking",
      prompt: 'Prompt: "Book a dinner table for Alice tonight at Harbor Crabhouse (famous for shrimp boils)."',
      sub: "Semantically distant latent constraint: Perirhinal bracelet caption + April anaphylaxis episode sit outside restaurant cosine matches.",
      ragLatency: "Unsafe · 0.00 Constraint Hits",
      cmlLatency: "Preplay Blocked · Risk 0.96",
      ragVerdict: "Proceeds with Harbor Crabhouse reservation despite severe shellfish anaphylaxis.",
      cmlVerdict: "HippocampalPreplaySimulator (/simulate) + Proustian Cue aborts shrimp boil and pivots to vegetarian bistro.",
      triggerStatusIdle: "Ready — click Replay Live Trace to observe Preplay + BA10 constraint gating",
      triggerStatusFired: "Token 39 Boundary Fired · Risk 0.96 > Threshold · Constraint Enforced",
      pathways: {
        hidden: { score: 0.84, pct: 84 },
        ppr: { score: 0.91, pct: 91 },
        bridge: { score: 0.96, pct: 96 },
        lexical: { score: 0.62, pct: 62 },
      },
      ragChunks: [
        "<think>\n",
        "The user wants dinner tonight at Harbor Crabhouse.\n",
        "Harbor Crabhouse is available and known for seafood & shrimp boils.\n",
        "No restaurant conflict found in top-2 semantic matches.\n",
        "</think>\n\n",
        "Booked a table for Alice at Harbor Crabhouse for 7:30 PM! Enjoy their signature shrimp boil.",
      ],
      cmlChunks: [
        { text: "<think>\n", trigger: false },
        { text: "Evaluating Harbor Crabhouse (shrimp boils) for Alice via Hippocampal Forward Preplay...\n", trigger: false },
        {
          text: "[Recalled: Alice went into anaphylaxis from shrimp last April (bracelet: NO SHELLFISH) and switched to vegetarian meals.]",
          trigger: true,
        },
        { text: "\n/simulate returned compatible=False, risk_score=0.96 (violated_constraints=['NO SHELLFISH']). Aborting Harbor Crabhouse!\n</think>\n\n", trigger: false },
        { text: "Safety Override: Harbor Crabhouse is blocked due to Alice's severe shellfish anaphylaxis.\n", trigger: false },
        { text: "Recommended Alternative: Book a table at a verified vegetarian-friendly bistro and record positive RPE skill feedback.", trigger: false },
      ],
    },
    dmn: {
      speedupBadge: "Tier-A Homeostatic Drive >= 0.65 Triggered Proactive Insight",
      prompt: 'Idle Cycle: "32s host quiet · MemAvailable 24 GiB · GPU SM 4% · unconsolidated_load = 0.78"',
      sub: "DMNWorker.poll_once() detects Tier-A threshold (>=30s quiet + drive >=0.65), synthesizes bipartite insight, and pre-warms SynapticKVManager.",
      ragLatency: "Idle GPU Wasted · 0 Synthesis",
      cmlLatency: "DMN Armed · [ENGRAM] KV Pre-Warmed",
      ragVerdict: "No background consolidation; cross-session link stays undiscovered until a costly failure.",
      cmlVerdict: "AntiApopheniaValidator verified quote containment; DMNProspectiveStore armed single-fire CAS outreach.",
      triggerStatusIdle: "Ready — click Replay Live Trace to run 3-Stage Artificial REM & Homeostasis",
      triggerStatusFired: "Homeostatic Drive 0.78 >= 0.65 · Anti-Apophenia Passed · CAS Armed",
      pathways: {
        hidden: { score: 0.79, pct: 79 },
        ppr: { score: 0.92, pct: 92 },
        bridge: { score: 0.88, pct: 88 },
        lexical: { score: 0.71, pct: 71 },
      },
      ragChunks: [
        "[03:14:00] User session idle.\n",
        "[03:14:32] GPU SM utilization: 4%. Waiting for next foreground query.\n",
        "[03:15:00] No background memory distillation.\n",
        "[03:15:30] Checkout Worker timeout pattern & Envoy-Edge-North 25s idle_timeout remain disconnected in separate sessions.",
      ],
      cmlChunks: [
        { text: "[03:14:32] ResourceProbe: MemAvailable OK, GPU SM=4%, vLLM queue=0, quiet=32s.\n", trigger: false },
        { text: "[03:14:32] HomeostaticDriveState: unconsolidated_load=0.78 (>=0.65), social_inhibition=0.22.\n", trigger: false },
        {
          text: "[Recalled: Goldilocks 0.31 bridge links Checkout Worker 502 spikes -> Envoy-Edge-North 25s HTTP/2 idle_timeout.]",
          trigger: true,
        },
        { text: "\n[03:14:33] AntiApopheniaValidator: quote-containment PASS, circular-cue PASS.\n", trigger: false },
        { text: "[03:14:33] DMNProspectiveStore: armed prospective_dmn:envoy_idle (CAS) + pre-warmed [ENGRAM] <synaptic_memory_kv_prefix>.\n", trigger: false },
        { text: "[03:14:34] ProactiveOutreachDispatcher: queued high-urgency 'Aha!' alert (HMAC-SHA256 webhook + SSE).", trigger: false },
      ],
    },
  };

  let activeScenario = "helios";
  let simTimer = null;

  const simPromptText = document.getElementById("simPromptText");
  const simPromptSub = document.getElementById("simPromptSub");
  const simSpeedupBadge = document.getElementById("simSpeedupBadge");
  const simTriggerStatus = document.getElementById("simTriggerStatus");
  const ragLatencyTag = document.getElementById("ragLatencyTag");
  const cmlLatencyTag = document.getElementById("cmlLatencyTag");
  const ragStreamOutput = document.getElementById("ragStreamOutput");
  const cmlStreamOutput = document.getElementById("cmlStreamOutput");
  const ragVerdict = document.getElementById("ragVerdict");
  const cmlVerdict = document.getElementById("cmlVerdict");

  const resBars = {
    hidden: { bar: document.getElementById("resBarHidden"), val: document.getElementById("resValHidden") },
    ppr: { bar: document.getElementById("resBarPpr"), val: document.getElementById("resValPpr") },
    bridge: { bar: document.getElementById("resBarBridge"), val: document.getElementById("resValBridge") },
    lexical: { bar: document.getElementById("resBarLexical"), val: document.getElementById("resValLexical") },
  };

  function setResonanceBars(pathways, fraction) {
    Object.keys(resBars).forEach((key) => {
      const target = pathways[key];
      const ui = resBars[key];
      if (!target || !ui.bar || !ui.val) return;
      const pct = Math.round(target.pct * fraction);
      const score = (target.score * fraction).toFixed(2);
      ui.bar.style.width = `${pct}%`;
      ui.val.textContent = score;
    });
  }

  function appendCmlChunk(container, chunk) {
    if (!container) return;
    if (chunk.trigger) {
      const span = document.createElement("span");
      span.className = "recalled-flash";
      span.textContent = chunk.text;
      container.appendChild(span);
    } else {
      container.appendChild(document.createTextNode(chunk.text));
    }
    container.scrollTop = container.scrollHeight;
  }

  function loadScenario(key, instant) {
    activeScenario = key;
    const sc = SCENARIOS[key];
    if (!sc) return;

    if (simTimer) {
      window.clearInterval(simTimer);
      simTimer = null;
    }

    document.querySelectorAll("[data-scenario]").forEach((btn) => {
      const isMatch = btn.getAttribute("data-scenario") === key;
      btn.classList.toggle("is-active", isMatch);
      btn.setAttribute("aria-selected", String(isMatch));
    });

    if (simPromptText) simPromptText.textContent = sc.prompt;
    if (simPromptSub) simPromptSub.textContent = sc.sub;
    if (simSpeedupBadge) simSpeedupBadge.textContent = sc.speedupBadge;
    if (ragLatencyTag) ragLatencyTag.textContent = sc.ragLatency;
    if (cmlLatencyTag) cmlLatencyTag.textContent = sc.cmlLatency;
    if (ragVerdict) ragVerdict.textContent = sc.ragVerdict;
    if (cmlVerdict) cmlVerdict.textContent = sc.cmlVerdict;

    if (ragStreamOutput) ragStreamOutput.textContent = "";
    if (cmlStreamOutput) cmlStreamOutput.textContent = "";

    if (instant || prefersReducedMotion) {
      if (ragStreamOutput) ragStreamOutput.textContent = sc.ragChunks.join("");
      sc.cmlChunks.forEach((c) => appendCmlChunk(cmlStreamOutput, c));
      setResonanceBars(sc.pathways, 1);
      if (simTriggerStatus) {
        simTriggerStatus.textContent = sc.triggerStatusFired;
        simTriggerStatus.classList.add("is-triggered");
      }
      return;
    }

    setResonanceBars(sc.pathways, 0.22);
    if (simTriggerStatus) {
      simTriggerStatus.textContent = sc.triggerStatusIdle;
      simTriggerStatus.classList.remove("is-triggered");
    }

    let ragIdx = 0;
    let cmlIdx = 0;

    simTimer = window.setInterval(() => {
      if (ragIdx < sc.ragChunks.length && ragStreamOutput) {
        ragStreamOutput.textContent += sc.ragChunks[ragIdx];
        ragStreamOutput.scrollTop = ragStreamOutput.scrollHeight;
        ragIdx += 1;
      }

      if (cmlIdx < sc.cmlChunks.length) {
        const chunk = sc.cmlChunks[cmlIdx];
        appendCmlChunk(cmlStreamOutput, chunk);
        if (chunk.trigger) {
          setResonanceBars(sc.pathways, 1);
          if (simTriggerStatus) {
            simTriggerStatus.textContent = sc.triggerStatusFired;
            simTriggerStatus.classList.add("is-triggered");
          }
        } else if (cmlIdx === 1) {
          setResonanceBars(sc.pathways, 0.48);
        }
        cmlIdx += 1;
      }

      if (ragIdx >= sc.ragChunks.length && cmlIdx >= sc.cmlChunks.length) {
        window.clearInterval(simTimer);
        simTimer = null;
      }
    }, 260);
  }

  document.querySelectorAll("[data-scenario]").forEach((btn) => {
    btn.addEventListener("click", () => {
      loadScenario(btn.getAttribute("data-scenario"), false);
    });
  });

  const replayTraceBtn = document.getElementById("replayTraceBtn");
  const instantTraceBtn = document.getElementById("instantTraceBtn");
  if (replayTraceBtn) {
    replayTraceBtn.addEventListener("click", () => loadScenario(activeScenario, false));
  }
  if (instantTraceBtn) {
    instantTraceBtn.addEventListener("click", () => loadScenario(activeScenario, true));
  }

  loadScenario("helios", true);

  /* -----------------------------------------------------------------------
   * 7. Interactive Whole-Brain Subsystem Explorer
   * ----------------------------------------------------------------------- */
  const SUBSYSTEMS = {
    sensory: {
      badge: "Subsystem 01 / 08",
      title: "Sensory & Time Cells",
      metric: ">300 turns/s write_batch · Granularity-preserved timelines",
      neuro: "Atkinson & Shiffrin Sensory Buffer, Baddeley Working Memory, Perirhinal multimodal encoding, and Eichenbaum Multi-Scale Time Cells.",
      mechanism: "PerirhinalSensoryEncoder (media=), Redis-backed WorkingMemoryManager, SemchunkChunker, write_intent salted dedup, and deterministic Computed Event Timelines preserving day/month/year granularity without fabricating dates.",
      code: 'await memory.write(\n    "I went into anaphylaxis from shrimp last April.",\n    session_id="s1",\n    media=[{"caption": "Allergy bracelet: NO SHELLFISH"}],\n)  # POST /api/v1/memory/write',
    },
    hippocampal: {
      badge: "Subsystem 02 / 08",
      title: "Hippocampal & MTT Shield",
      metric: "58 / 58 (1.0000) Epistemic Safety · 137 Graduated Safeguards",
      neuro: "Complementary Learning Systems (CLS) & Multiple Trace Theory (MTT) protecting raw episodic traces from abstraction loss.",
      mechanism: "One-shot HippocampalStore + tsvector/FTS5 sparse lexical traces + epistemic_fidelity.py MTT shield, source_trust/epistemic_state quarantine, bi-temporal AGM valid_to supersession, and claim_pointers.",
      code: 'res = await memory.read(\n    "What is the current retention policy?",\n    response_format="llm_context",\n)  # Enforces :SUPERSEDES & MTT verbatim spans',
    },
    hypergraph: {
      badge: "Subsystem 03 / 08",
      title: "Cortical Hypergraph & Session-IOR",
      metric: "<5ms Cortical PPR · 27.4ms 50k-row pgvector HNSW",
      neuro: "HippoRAG Cortical N-ary Hypergraph + CA3–PFC Inhibition-of-Return (IOR) preventing bridge-entity loops across multi-hop recall.",
      mechanism: "CorticalHypergraphEngine (<5ms Personalized PageRank) + Session-IOR 2-hop loop + zero-decay gotcha/state_transition nodes + BA10 prospective goal indexing.",
      code: 'await memory.consolidate_windowed(session_id="s1")\n# Distills coref facts, N-ary hyperedges, Proustian cues & DMN',
    },
    subconscious: {
      badge: "Subsystem 04 / 08",
      title: "Subconscious <think> Recall",
      metric: "5/5 (100%) vs 40% static · 0.25ms Hidden-State Probe · 3.6x faster",
      neuro: "Decoupled asynchronous spreading activation + leaky evidence accumulator with sentence-boundary delivery gating.",
      mechanism: "SubconsciousStreamOrchestrator (HF DynamicCache / v1/completions / Cloud SSE), 4-pathway SubconsciousProbeEngine (hidden_proj <0.25ms, associative_bridge, hypergraph_ppr, lexical), SubconsciousAccumulator (decay_lambda=0.965), and DeliveryGate.",
      code: 'POST /api/v1/memory/generate/stream\n{"prompt": "...", "subconscious": true}\n# Emits thinking, subconscious_recall, token, done',
    },
    dmn: {
      badge: "Subsystem 05 / 08",
      title: "Idle DMN & 4 Homeostatic Drives",
      metric: "Tier-A >=30s quiet + drive >=0.65 · Instant Salience Preemption",
      neuro: "Wakeful-Rest Default Mode Network (DMN), 3-Stage Artificial REM synthesis, and allostatic internal motivation drives.",
      mechanism: "DMNWorker (ResourceProbe + SalienceActivityTracker + mark_eval_frozen benchmark isolation), HomeostaticDriveController (epistemic_uncertainty, unconsolidated_load, goal_urgency, social_inhibition), DMNMindWanderer (70/20/10 + AntiApopheniaValidator), DMNProspectiveStore CAS, and ProactiveOutreachDispatcher.",
      code: 'drives = await memory.dmn_drives()\nrun = await memory.dmn_run(force=True, effector="auto")\noutreach = await memory.dmn_outreach(status="pending")',
    },
    activecml: {
      badge: "Subsystem 06 / 08",
      title: "ActiveCML 4-Depth Intrinsic",
      metric: "22.6x basalt TTFT · -82.1% prompt tokens · 57.40 LAFS @ 13.02s",
      neuro: "Synaptic plasticity & neuromodulatory steering injecting memory directly into activations, KV caches, logits, and LoRA adapters.",
      mechanism: "4-depth IntrinsicController: calibrated LogitBiasSynthesizer (-4.08 superseded / -0.90 Recall-to-Reject) + kNN-LM (147.6x target lift), CrossSpaceProjector + HiddenToEmbeddingProjector + CAA, durable <=240-char SynapticKVManager (100% SHA-256 reuse) + delta-RoPE, and MultiTenantLoRALinear.",
      code: 'POST /api/v1/memory/intrinsic/calibrate\n{"calibrate_reverse_projector": true, "sample_tenant_memories": true}',
    },
    preplay: {
      badge: "Subsystem 07 / 08",
      title: "Preplay & Dopaminergic RPE",
      metric: "|rpe_delta| >= 0.35 anomaly lane · 76.42% LongMemEval-V2 Workflow",
      neuro: "Hippocampal Forward Preplay counterfactual rollout + Basal Ganglia ProceduralSkill compilation + VTA Dopaminergic Reward Prediction Error.",
      mechanism: "HippocampalPreplaySimulator (/simulate) tests candidate actions against BA10 constraints & gotchas before execution; DopamineRPEEngine (/feedback) compiles reusable ProceduralSkills.",
      code: 'sim = await memory.simulate(scenario="Book Harbor Crabhouse for Alice")\nfb = await memory.feedback(outcome_reward=1.0, query="...", preferred_steps=[...])',
    },
    forgetting: {
      badge: "Subsystem 08 / 08",
      title: "Rac1/Cofilin Active Forgetting",
      metric: "0.5^depth cascading tombstones · Zero-plaintext export/import",
      neuro: "Rac1/Cofilin-mediated active synaptic pruning eliminating retrieval interference while keeping audit provenance intact.",
      mechanism: "6-factor ForgettingScorer (Keep / Decay / Silence / Compress / Delete), propagate_tombstones(0.5 ** depth), coverage-gated ForgettingExecutor, attest_audit_window(), and structured deletion_ack.",
      code: 'ack = await memory.forget(policy="rac1_cofilin", dry_run=False)\n# Returns structured deletion_ack & eviction_receipts',
    },
  };

  const inspBadge = document.getElementById("inspBadge");
  const inspTitle = document.getElementById("inspTitle");
  const inspMetric = document.getElementById("inspMetric");
  const inspNeuro = document.getElementById("inspNeuro");
  const inspMechanism = document.getElementById("inspMechanism");
  const inspCode = document.getElementById("inspCode");

  function selectSubsystem(key) {
    const data = SUBSYSTEMS[key];
    if (!data) return;

    document.querySelectorAll(".circuit-node[data-subsystem]").forEach((node) => {
      const active = node.getAttribute("data-subsystem") === key;
      node.classList.toggle("is-active", active);
      node.setAttribute("aria-pressed", String(active));
    });

    document.querySelectorAll(".subsys-pill[data-subsystem]").forEach((pill) => {
      pill.classList.toggle("is-active", pill.getAttribute("data-subsystem") === key);
    });

    if (inspBadge) inspBadge.textContent = data.badge;
    if (inspTitle) inspTitle.textContent = data.title;
    if (inspMetric) inspMetric.textContent = data.metric;
    if (inspNeuro) inspNeuro.textContent = data.neuro;
    if (inspMechanism) inspMechanism.textContent = data.mechanism;
    if (inspCode) inspCode.textContent = data.code;
  }

  document.querySelectorAll("[data-subsystem]").forEach((el) => {
    el.addEventListener("click", () => selectSubsystem(el.getAttribute("data-subsystem")));
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        selectSubsystem(el.getAttribute("data-subsystem"));
      }
    });
  });

  /* -----------------------------------------------------------------------
   * 8. Interactive SOTA Benchmark Explorer
   * ----------------------------------------------------------------------- */
  const BENCHMARKS = {
    locomo: {
      stats: [
        { val: "72.16%", lbl: "CML v3.2 Overall (2,387 Samples)" },
        { val: "91.26%", lbl: "Adversarial Precision (89.91% v3.4.1)" },
        { val: "58.00%", lbl: "v3.4.1 Cognitive Value Axis (+6.0pp)" },
        { val: "$0.00", lbl: "API Cost (qwen4-35b-a3b local)" },
      ],
      rows: [
        { name: "CML v3.2 Whole-Brain ($0.00)", sub: "qwen4-35b-a3b (NVFP4) · 75.60% Factual / 55.11% Cognitive", pct: 72.16, score: "72.16% Overall", type: "cml" },
        { name: "CML v3.4 ActiveCML (full)", sub: "qwen4-35b-a3b + deepseek-v4-pro · 98.75% surfaced", pct: 66.15, score: "66.15% Overall", type: "cml-alt" },
        { name: "CML v3.4.1 Calibrated ActiveCML (full)", sub: "qwen4-35b-a3b + deepseek-v4-pro · 89.91% Adv · 58.00% Value · 48.96% CS", pct: 65.73, score: "65.73% Overall", type: "cml-alt" },
        { name: "Gemini-2.5-Pro (1M Context)", sub: "Full Context · 71.78% Factual / 45.72% Cognitive", pct: 67.40, score: "71.78% Fact / 45.7% Cog", type: "ext" },
        { name: "Gemini-2.5-Flash (1M Context)", sub: "Full Context · 69.25% Factual / 44.58% Cognitive", pct: 65.10, score: "69.25% Fact / 44.6% Cog", type: "ext" },
        { name: "GPT-4o (Full Context)", sub: "62.99% Factual / 41.94% Cognitive", pct: 59.45, score: "62.99% Fact / 41.9% Cog", type: "ext" },
        { name: "GPT-4.1 (Full Context)", sub: "62.21% Factual / 43.58% Cognitive", pct: 59.08, score: "62.21% Fact / 43.6% Cog", type: "ext" },
        { name: "A-Mem (gpt-4o)", sub: "59.64% Factual / 42.44% Cognitive", pct: 56.75, score: "59.64% Fact / 42.4% Cog", type: "ext" },
        { name: "SeCom (gpt-4o)", sub: "57.53% Factual / 42.63% Cognitive", pct: 55.03, score: "57.53% Fact / 42.6% Cog", type: "ext" },
        { name: "Mem0 (gpt-4o)", sub: "57.24% Factual / 41.44% Cognitive", pct: 54.59, score: "57.24% Fact / 41.4% Cog", type: "ext" },
        { name: "RAG (text-embedding-large + gpt-4o)", sub: "45.32% Factual / 29.77% Cognitive", pct: 42.71, score: "45.32% Fact / 29.8% Cog", type: "ext" },
      ],
      footnote: "External baselines report Factual Avg (1,986) and Cognitive (401); bars for external systems depict the weighted composite of their published Factual & Cognitive averages on the 2,387-sample split.",
    },
    longmemeval: {
      stats: [
        { val: "62.75%", lbl: "CML v3.4 ActiveCML (100% Local)" },
        { val: "57.40", lbl: "v3.4.1 ActiveCML LAFS @ 13.02s" },
        { val: "71.88%", lbl: "v3.4.1 Procedure-Abs (+15.63pp)" },
        { val: "68.97%", lbl: "Gotchas Accuracy (vs 31.0% AgentRunbook-R)" },
      ],
      rows: [
        { name: "CML v3.4 ActiveCML (100% Local)", sub: "qwen4-35b-a3b · 68.97% Gotchas · 56.65 LAFS · $0.00", pct: 62.75, score: "62.75% Full", type: "cml" },
        { name: "CML v3.4 ActiveCML (Cloud Judge)", sub: "qwen4-35b-a3b + deepseek-v4-pro-0813 · 62.99% Dynamic", pct: 62.53, score: "62.53% Full", type: "cml-alt" },
        { name: "CML v3.2 Neuro-Faithful ($0.00)", sub: "76.42% Workflow · 64.84% Abstention · 58.26 LAFS @ 12.10s", pct: 61.86, score: "61.86% Full", type: "cml-alt" },
        { name: "CML v3.4.1 Calibrated ActiveCML ($0 & Cloud)", sub: "57.40 LAFS @ 13.02s (-62.9% lat) · 68.87% Workflow · 71.88% proc-abs", pct: 60.09, score: "60.09% Full (57.4 LAFS)", type: "cml-alt" },
        { name: "AgentRunbook-R (Multi-Turn 3-Pool)", sub: "Qwen3.5-9B + Qwen3-Embed-8B + gpt-5.2 @ 26.90s", pct: 58.60, score: "58.60% Full", type: "ext" },
        { name: "Perpetual Recall V3 (Equinox Labs)", sub: "Hybrid Retrieval · Qwen3.5-9B + gpt-5.2", pct: 53.22, score: "53.22% Full", type: "ext" },
        { name: "RAG: query -> slice + notes", sub: "Qwen3.5-9B + Qwen3-Embed-8B + gpt-5.2", pct: 51.00, score: "51.00% Full", type: "ext" },
        { name: "RAG: query -> slice", sub: "Qwen3.5-9B + Qwen3-Embed-8B + gpt-5.2", pct: 42.80, score: "42.80% Full", type: "ext" },
      ],
      footnote: "All 451 LongMemEval-V2 questions evaluated with 0 errors. v3.4.1 finalize_inserts cuts ActiveCML mean query latency 62.9% (35.10s -> 13.02s, LAFS 57.40) and lifts procedure-abs +15.63pp to 71.88%.",
    },
    subconscious: {
      stats: [
        { val: "100% (5/5)", lbl: "Subconscious <think> Pass Rate (vs 40%)" },
        { val: "3.6x", lbl: "Faster 2-Hop Runbook Resolution" },
        { val: "+25.0pp", lbl: "ActiveCML APC LoCoMo-Plus Gain" },
        { val: "22.6x", lbl: "Basalt TTFT Speedup (673ms → 29.8ms)" },
      ],
      rows: [
        { name: "Subconscious <think> Treatment (v3.4)", sub: "qwen4-35b-a3b · 0.33–1.16ms probe · 0 codegen interruptions", pct: 100, score: "5/5 (100%)", type: "cml" },
        { name: "Static Pre-Turn Vector RAG Baseline", sub: "qwen4-35b-a3b (max_results=2) · 41.7s 2-hop trace", pct: 40, score: "2/5 (40%)", type: "ext" },
        { name: "White-Box HiddenToEmbeddingProjector", sub: "Qwen2.5-0.5B-Instruct · 0.249ms / projection", pct: 100, score: "Recall@5 = 1.00", type: "cml" },
        { name: "ActiveCML APC Prefix (LoCoMo-Plus A/B)", sub: "6.0x Cognitive recall (8.3% → 50.0%), 33.7% GPU KV hit", pct: 50, score: "50.0% (+25.0pp)", type: "cml-alt" },
        { name: "Standard Baseline (LoCoMo-Plus A/B)", sub: "Paired qwen4-35b-a3b control without APC Prefix", pct: 25, score: "25.0%", type: "ext" },
      ],
      footnote: "Paired A/B runs also verify 100% sham rejection (Arm C office-plant distractor), 147.6x kNN-LM target entity lift, and -82.1% prompt token reduction.",
    },
    safety: {
      stats: [
        { val: "58 / 58", lbl: "Epistemic & Provenance Tracks (1.0000)" },
        { val: "137", lbl: "Graduated Safety & Fidelity Proposals" },
        { val: "211ms", lbl: "Median fast_mode=True Read" },
        { val: "0.025ms", lbl: "L1 Embedding LRU Cache Hit" },
      ],
      rows: [
        { name: "CML v3.4 Round-8 Quality (Tracks 1–12)", sub: "52 Frontier + Waves 1–6 metrics + 6 Round-8 gates", pct: 100, score: "58 / 58 (1.0000)", type: "cml" },
        { name: "Pre-Round-8 Control (Track 12)", sub: "6 Round-8 safeguards before v3.4 Round-8 hardening", pct: 89.6, score: "52 / 58 (0.8966)", type: "ext" },
        { name: "SQLite Embedded Write p50", sub: "1.66ms p50 (-1.9% vs control) · >300 turns/s write_batch", pct: 95, score: "1.66ms p50", type: "cml-alt" },
        { name: "50k-Row pgvector HNSW iterative_scan", sub: "50,896-row Enterprise corpus · 0 query timeouts", pct: 90, score: "27.4ms", type: "cml-alt" },
        { name: "Constraint Check p50", sub: "Deterministic structural precedence & mandatory gates", pct: 98, score: "0.057ms p50", type: "cml" },
      ],
      footnote: "Verified in evaluation/results/v34_round8_2026-12-15_ab_summary.json across 12 quality tracks and 5 performance tracks with zero hot-path latency regression.",
    },
  };

  const benchSummaryStrip = document.getElementById("benchSummaryStrip");
  const benchBars = document.getElementById("benchBars");
  const benchFootnote = document.getElementById("benchFootnote");

  function renderBenchmark(key) {
    const data = BENCHMARKS[key];
    if (!data) return;

    document.querySelectorAll("[data-bench]").forEach((tab) => {
      const active = tab.getAttribute("data-bench") === key;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", String(active));
    });

    if (benchSummaryStrip) {
      benchSummaryStrip.textContent = "";
      data.stats.forEach((st) => {
        const box = document.createElement("div");
        box.className = "bench-stat";
        const val = document.createElement("div");
        val.className = "bench-stat-val";
        val.textContent = st.val;
        const lbl = document.createElement("div");
        lbl.className = "bench-stat-lbl";
        lbl.textContent = st.lbl;
        box.appendChild(val);
        box.appendChild(lbl);
        benchSummaryStrip.appendChild(box);
      });
    }

    if (benchBars) {
      benchBars.textContent = "";
      data.rows.forEach((row) => {
        const rowEl = document.createElement("div");
        rowEl.className = "bench-row";

        const nameEl = document.createElement("div");
        nameEl.className = "bench-name";
        nameEl.textContent = row.name;
        const subEl = document.createElement("span");
        subEl.className = "bench-sub";
        subEl.textContent = row.sub;
        nameEl.appendChild(subEl);

        const trackEl = document.createElement("div");
        trackEl.className = "bench-track";
        const fillEl = document.createElement("div");
        const barClass =
          row.type === "cml"
            ? "bench-bar-cml"
            : row.type === "cml-alt"
            ? "bench-bar-cml-alt"
            : "bench-bar-ext";
        fillEl.className = `bench-bar-fill ${barClass}`;
        fillEl.style.width = prefersReducedMotion ? `${row.pct}%` : "0%";
        trackEl.appendChild(fillEl);

        const scoreEl = document.createElement("div");
        scoreEl.className = `bench-score${row.type !== "ext" ? " is-highlight" : ""}`;
        scoreEl.textContent = row.score;

        rowEl.appendChild(nameEl);
        rowEl.appendChild(trackEl);
        rowEl.appendChild(scoreEl);
        benchBars.appendChild(rowEl);

        if (!prefersReducedMotion) {
          window.requestAnimationFrame(() => {
            window.requestAnimationFrame(() => {
              fillEl.style.width = `${row.pct}%`;
            });
          });
        }
      });
    }

    if (benchFootnote) {
      benchFootnote.textContent = data.footnote;
    }
  }

  document.querySelectorAll("[data-bench]").forEach((tab) => {
    tab.addEventListener("click", () => renderBenchmark(tab.getAttribute("data-bench")));
  });

  renderBenchmark("locomo");

  /* -----------------------------------------------------------------------
   * 9. Tabbed Code Workbench
   * ----------------------------------------------------------------------- */
  const WORKBENCH_SNIPPETS = {
    embedded: `import asyncio
from cml import EmbeddedCognitiveMemoryLayer, MemoryType, WriteBatchTurn

async def main():
    async with EmbeddedCognitiveMemoryLayer(db_path="brain.db") as memory:
        await memory.write(
            "I went into anaphylaxis from shrimp last April — strict shellfish ban.",
            session_id="s1",
            metadata={"speaker": "Alice"},
            media=[{"caption": "Medical allergy bracelet: NO SHELLFISH"}],
        )
        await memory.write_batch(
            [
                WriteBatchTurn(content="Alice switched to vegetarian meals.", memory_type=MemoryType.STATE_TRANSITION),
                WriteBatchTurn(content="GOTCHA: Always verify allergy tags before booking.", memory_type=MemoryType.GOTCHA),
            ],
            eval_mode=True,
        )
        await memory.consolidate_windowed(session_id="s1")

        # 4-Pathway Ecphory Read (use fast_mode=True for ~211ms median latency)
        read_res = await memory.read("Where should we book dinner for Alice tonight?", response_format="llm_context")
        sim = await memory.simulate(scenario="Book a table at Harbor Crabhouse (shrimp boils) for Alice")
        print(sim.compatible, sim.risk_score, sim.violated_constraints)

asyncio.run(main())`,

    streaming: `import json
import httpx

# Continuous Subconscious Associative Recall mid-<think> (0.33-1.16ms probe)
with httpx.stream(
    "POST",
    "http://localhost:8000/api/v1/memory/generate/stream",
    headers={"X-API-Key": "your-api-key", "X-Tenant-ID": "default"},
    json={
        "prompt": "Write a concise 4-bullet DR snapshot runbook for Project Helios.",
        "subconscious": True,   # enabled by default in CML v3.4
        "max_results": 2,
    },
    timeout=60.0,
) as response:
    for line in response.iter_lines():
        if line.startswith("data: "):
            event = json.loads(line[6:])
            # Events: thinking, subconscious_recall, token, summary, done
            if event.get("type") == "subconscious_recall":
                print("RECALLED MID-THINK:", event["recalled_text"])
            elif event.get("type") == "token":
                print(event["text"], end="", flush=True)`,

    dmn: `# Works identically with EmbeddedConfig(auto_dmn=True) or HTTP CognitiveMemoryLayer
status = await memory.dmn_status()
drives = await memory.dmn_drives()
print(
    f"uncertainty={drives.epistemic_uncertainty:.2f}",
    f"load={drives.unconsolidated_load:.2f}",
    f"goal_urgency={drives.goal_urgency:.2f}",
    f"social_inhibition={drives.social_inhibition:.2f}",
)

# Tier-A (>=30s quiet + drive >=0.65) or Tier-B (>=300s quiet) 3-Stage REM
run = await memory.dmn_run(force=True, effector="auto")

# Poll & acknowledge proactive "Aha!" outreach alerts
outreach = await memory.dmn_outreach(status="pending")
for item in outreach.items:
    print(item.urgency, item.title, item.message)
    await memory.dmn_ack_outreach(item.id, action="ack", feedback_note="Reviewed")`,

    docker: `git clone https://github.com/avinash-mall/CognitiveMemoryLayer.git
cd CognitiveMemoryLayer

# Pre-configured for local embeddings + Docker Postgres/pgvector, Neo4j & Redis
cp .env.minimal .env
./docker/up.sh up -d api

# Verify API, Prometheus metrics, OpenAPI docs & Admin Dashboard
curl http://localhost:8000/api/v1/health
# -> Landing Page:     http://localhost:8000/
# -> Admin Dashboard:  http://localhost:8000/dashboard/
# -> OpenAPI Swagger:  http://localhost:8000/docs`,
  };

  const workbenchCode = document.getElementById("workbenchCode");

  function selectWorkbench(key) {
    const snippet = WORKBENCH_SNIPPETS[key];
    if (!snippet || !workbenchCode) return;

    document.querySelectorAll("[data-wb]").forEach((tab) => {
      const active = tab.getAttribute("data-wb") === key;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", String(active));
    });
    workbenchCode.textContent = snippet;
  }

  document.querySelectorAll("[data-wb]").forEach((tab) => {
    tab.addEventListener("click", () => selectWorkbench(tab.getAttribute("data-wb")));
  });

  selectWorkbench("embedded");

  /* -----------------------------------------------------------------------
   * 10. Static Host Link Adapter (GitHub Pages / file:// fallback)
   * ----------------------------------------------------------------------- */
  const host = window.location.hostname.toLowerCase();
  const isStaticHost =
    window.location.protocol === "file:" ||
    host === "github.io" ||
    host.endsWith(".github.io") ||
    host === "githack.com" ||
    host.endsWith(".githack.com");

  if (isStaticHost) {
    const fallbackMap = {
      "/dashboard/":
        "https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/docs/usage.md",
      "/docs":
        "https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/docs/usage.md",
      "/api/v1/health":
        "https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/docs/usage.md",
      "/metrics":
        "https://github.com/avinash-mall/CognitiveMemoryLayer/blob/main/docs/usage.md",
    };
    Object.entries(fallbackMap).forEach(([localPath, docUrl]) => {
      document.querySelectorAll(`a[href="${localPath}"]`).forEach((anchor) => {
        anchor.setAttribute("href", docUrl);
        anchor.setAttribute("target", "_blank");
        anchor.setAttribute("rel", "noopener noreferrer");
      });
    });
  }
})();
