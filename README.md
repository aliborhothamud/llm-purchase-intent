# LLM Purchase Intent

**English** · [Português](README.pt-BR.md)

**Purchase-intent research with a synthetic LLM consumer panel**, using the **SSR (Semantic Similarity Rating)**
method from PyMC Labs and Colgate-Palmolive, packaged as a Claude Code skill and adapted to Brazilian Portuguese.

You describe the product and the variants you want to compare (price, plan, offer). 100 personas sampled from your
audience answer each one in free text, and the embedding of each answer becomes a 1–5 rating. You get the ranking of
the variants, the size of each difference with a confidence interval, the objections, and what would make people buy.

> **Use it to rank concepts and surface objections before you spend money on real research.
> It is not a conversion rate.** Read [Limitations](#limitations) before quoting any number.

> The skill instructions (`SKILL.md`) and the default anchor statements are in Portuguese, because the panels it
> simulates are Brazilian. The method itself is language-agnostic: swap the anchors and prompts to run it in English.

---

## 1. Where this comes from: the paper

> Benjamin F. Maier, Ulf Aslak, Luca Fiaschi, Nina Rismal, Kemble Fletcher, Christian C. Luhmann, Robbie Dow,
> Kli Pappas, Thomas V. Wiecki. **LLMs Reproduce Human Purchase Intent via Semantic Similarity Elicitation of
> Likert Ratings.** arXiv:2510.08338, 2025. [arxiv.org/abs/2510.08338](https://arxiv.org/abs/2510.08338)

- **Who:** seven authors from [PyMC Labs](https://www.pymc-labs.com) (a Bayesian statistics consultancy, the team
  behind the PyMC library) and two from **Colgate-Palmolive** (New York): Robbie Dow and Kli Pappas. The
  corresponding authors are Benjamin F. Maier (PyMC Labs) and Kli Pappas (Colgate-Palmolive).
- **When:** v1 on 9 October 2025, revised up to v3 on 27 October 2025. 28 pages, 35 figures, CC BY 4.0 license.
- **Official implementation:** [pymc-labs/semantic-similarity-rating](https://github.com/pymc-labs/semantic-similarity-rating)
  (Python, Apache-2.0). **This repo neither uses nor copies that code:** it is an independent implementation of the
  method described in the paper, with different anchors, prompts and readings (see [section 5](#5-what-changes-in-this-replication)).
- **Coverage:** the result circulated as "AI can predict what you'll buy"
  ([VentureBeat](https://venturebeat.com/ai/this-new-ai-technique-creates-digital-twin-consumers-and-it-could-kill-the),
  [Decrypt](https://decrypt.co/343838/ai-models-might-be-able-to-predict-what-youll-buy-better-than-you-can),
  [Research Live](https://www.research-live.com/article/news/llms-could-simulate-human-survey-responses-finds-study/id/5143836)).
  The paper is more modest than the headlines: it measures **stated intent**, not purchases.

### Why a consumer-goods company wants this

Companies like Colgate test dozens of **product concepts** (an image with a name, a benefit and a price) with
consumer panels before deciding what to launch. The paper opens by noting that consumer research costs companies
billions of dollars a year. Each panel round takes weeks and is expensive, and most concepts tested die there.

If an LLM could reliably play the consumer, a company could **screen dozens of concepts on a synthetic panel** and
send only the promising ones to a human panel. That is PyMC Labs' explicit pitch in their
[launch post](https://www.pymc-labs.com/blog-posts/AI-based-Customer-Research): test more ideas, faster, and save the
expensive panel for the finalists.

### The problem they solved

The obvious approach is to ask the LLM: "on a scale of 1 to 5, how likely are you to buy?". The paper calls this
**DLR (Direct Likert Rating)** and shows why it fails: the model almost always answers **3**, the "safe" option, and
almost never 1 or 5, while real people answer mostly 4 or 5. The average still ranks products reasonably (about 80%
of the attainable correlation), but the **distribution** is wrong: KS similarity of 0.26 for GPT-4o and 0.39 for
Gemini 2.0 Flash. Pushing the model toward the extremes in the prompt improves the distribution and hurts the ranking.

## 2. How SSR works

```
persona (age, income, region…) ───┐
product concept ──────────────────┼─► LLM answers in FREE TEXT, no numbers
                                  │   "I probably wouldn't buy it, I already use a brand I like…"
                                  ▼
                       embedding of the answer
                                  │  cosine similarity with 5 anchor statements
                                  │  ("I definitely would not buy it" … "I definitely would buy it")
                                  ▼
            p(rating) ∝ similarity − minimum similarity      → distribution over 1–5
            averaged over 6 anchor sets                         (not a single score)
```

1. **Persona:** each synthetic consumer gets a demographic profile (in the paper: age, gender, income, region,
   ethnicity).
2. **Free text:** the LLM reads the concept and says, in words, how likely it is to buy and why.
3. **Mapping:** the answer is compared by embedding (OpenAI `text-embedding-3-small` in the paper) with five
   reference statements, one per scale point. Subtracting the minimum similarity is what keeps the distribution from
   coming out flat, since all similarities are close to each other. The result is averaged over six statement sets.
4. **Panel:** the survey's distribution is the mean of the individual distributions.

The paper compares three methods: **DLR** (direct rating), **FLR** (the free text is rated by a second "Likert
expert" LLM) and **SSR** (the free text is rated by embedding similarity).

## 3. How it worked on Colgate's data

**The data.** 57 real surveys of **personal-care product concepts**, with 150 to 400 US participants each,
**9,300 human responses** in total, run on a digital consumer-research platform. The paper only says the surveys
were conducted by "a leading corporation in that market" and does not name it; two of the authors are from
Colgate-Palmolive. The real average purchase intent was 4.0 out of 5, quite optimistic.

**The metrics.**
- **Correlation attainment (ρ):** the correlation between synthetic and real survey means, divided by the ceiling,
  which is the correlation between two random halves of the real respondents (how much humans agree with themselves
  on a retest). 100% = as good as rerunning the survey with other people.
- **KS similarity:** 1 minus the Kolmogorov–Smirnov distance between the rating distributions. 1 = identical.

**The results** (concept shown as an image, full persona):

| Method | ρ GPT-4o | ρ Gemini 2.0 Flash | KS GPT-4o | KS Gemini |
|---|---|---|---|---|
| DLR: direct rating | ~80% | ~80% | 0.26 | 0.39 |
| FLR: free text + LLM rater | 85% | 90% | 0.72 | 0.59 |
| **SSR: free text + embedding** | **90%** | ~90% | **0.88** | **0.80** |
| LightGBM trained on half the surveys | 65% | — | 0.80 | — |

SSR reaches **90% of human test-retest reliability** with a realistic distribution. The abstract says "KS > 0.85",
but that holds for GPT-4o; Gemini lands at 0.80. A traditional machine-learning model, trained on the real data,
loses to the LLM with no training at all.

**What else the paper found:**
- **The persona is where the signal comes from.** Without demographics the distribution still looks right
  (KS 0.91, mean 4.0), but ranking drops from ~92% to ~50%. Without a concrete profile the LLM rates everything
  positively and alike.
- **Demographics partly replicated.** The inverted-U of intent by age and the effect of income (people who report
  financial strain buy less) showed up in the synthetic consumers. Gender and region did not.
- **Product attributes replicated:** category, concept source and price tier moved synthetic intent in the same
  direction as real intent.
- **Images help.** A text-only concept lowered GPT-4o's correlation from 90% to 82.5% (paper's table).
- **Qualitative bonus:** the free-text answers say *why* the person would or wouldn't buy. The authors observed less
  positivity bias than in human panels.

**What is not known.** The paper reports no production use at Colgate, no cost and no time saved: it is a
retrospective validation that compares the synthetic panel against surveys the company had already run. The anchor
statements were hand-tuned on the same 57 surveys, so generalization to other categories was not tested.

## 4. Why replicate it

The paper validated the method for a multinational with a consumer-research budget and decades of survey data. The
people who need it most have neither: founders and small teams launching consumer products, who have to decide
price, plan and paywall **before** there are customers to ask, and for whom a commissioned panel does not fit the
budget.

The authors' own proposed use is exactly that: **screen concepts** (price, plan, what the paid tier offers) on a
cheap synthetic panel, find the objections, and take only the two or three surviving hypotheses to real people.
This skill packages that workflow so it runs in an afternoon, in Portuguese, on a laptop, with the safeguards the
paper's results call for: a concrete persona for every respondent, a paired comparison with confidence intervals,
and a report that says what the numbers cannot claim.

We piloted it on 600 answers (100 personas × 6 pricing concepts for a consumer app). Two lessons from that pilot are
built into the skill: change **one variable per concept**, or you cannot tell which change moved intent; and read
the **first sentence** separately (next section).

## 5. What changes in this replication

| | Paper | This skill |
|---|---|---|
| Language and market | English, US | Portuguese, Brazil |
| LLM | GPT-4o, Gemini 2.0 Flash | Claude Sonnet, via the `claude -p` CLI with neutral settings |
| Embedding | OpenAI `text-embedding-3-small` | `paraphrase-multilingual-mpnet-base-v2`, local, free |
| Anchors | 6 sets × 5, tuned on the real data | 6 sets × 5 in Portuguese, written per action ("would subscribe", "would buy") |
| Stimulus | concept image | text only |
| Personas | demographics of the real respondents | sampled from weighted attributes, with conditional attributes (occupation × age) |
| Validation | against 9,300 human responses | **none yet** (see next step) |
| Readings | full answer | full answer **and first sentence only**, plus a bootstrapped paired comparison |

**The first-sentence reading is ours.** Claude's answers are long, with a verdict and reasons, and the full answer
pulls every rating toward 3: in the pilot, six variants landed within 0.10 points of each other. The first sentence
is the verdict ("I'd hardly subscribe.") and spread the same concepts over 0.83 points, matching a human reading of
the answers. We report both.

## Limitations

1. **No human anchor.** The paper could claim "90%" because it had 9,300 real answers to compare against. Here there
   are none. Absolute numbers are not conversion rates and do not belong in a pitch.
2. **The scale compresses** with long answers, hence the first-sentence reading.
3. **Segments barely separate:** personas described by attributes resemble each other. The paper itself could not
   replicate gender and region.
4. **The local embedding gets negation wrong:** "I'd never pay, the free plan is enough" still puts ~15% weight on 5.
5. **Stated intent is not purchase.** The paper says the same: a synthetic consumer has no budget, cultural context
   or marketing exposure.
6. **The LLM tends to like whatever is well described.** The prompt asks for honesty and real objections; that
   reduces the bias, it does not remove it.

**The next step that turns this into data:** ask the same open question to 30–50 real users and run their answers
through the same `ssr.py`. The gap between the real and the synthetic panel measures the bias and recalibrates the
anchors. That is the validation the paper did and this replication has not done yet.

## Install and use

As a Claude Code skill:

```bash
git clone https://github.com/aliborhothamud/llm-purchase-intent ~/.claude/skills/llm-purchase-intent
```

Then ask Claude something like "test purchase intent for the paid plan at R$ 19.90 vs R$ 29.90". `SKILL.md` drives
the rest: build `estudo.json`, show the cost, generate, measure and write the report.

Without Claude Code driving:

```bash
PY=$(scripts/setup.sh)                                    # venv in ~/.cache/pesquisa-ssr (once)
cp references/estudo-exemplo.json my-study/estudo.json    # edit product, audience and concepts
$PY scripts/ssr.py custo           my-study/estudo.json   # number of calls and time
$PY scripts/ssr.py checar-ancoras  my-study/estudo.json   # anchor sanity check
$PY scripts/ssr.py gerar           my-study/estudo.json   # 1 `claude -p` call per persona × concept
$PY scripts/ssr.py ssr             my-study/estudo.json   # resultado.json + resultado.md
$PY scripts/ssr.py condicoes       my-study/estudo.json   # "only if / as long as" sentences
```

Requirements: Python 3.10+, the [Claude Code CLI](https://claude.com/claude-code) logged in (generation uses its
quota) and ~1 GB for the embedding model.

## Layout

```
SKILL.md                          instructions Claude follows (Portuguese)
scripts/ssr.py                    personas, generation, SSR, paired comparison, conditions
scripts/setup.sh                  creates the venv and downloads the embedding model
references/estudo-exemplo.json    a fictional coffee-subscription study, as a template
```

## Credits and license

- Method: Maier et al., 2025, [arXiv:2510.08338](https://arxiv.org/abs/2510.08338), PyMC Labs and Colgate-Palmolive
  (CC BY 4.0). All credit for the idea and the validation is theirs.
- Official implementation of the method: [pymc-labs/semantic-similarity-rating](https://github.com/pymc-labs/semantic-similarity-rating) (Apache-2.0).
- This repo: independent implementation, [MIT](LICENSE) license. Not affiliated with PyMC Labs or Colgate-Palmolive.

**Sources for this page:** [the paper on arXiv](https://arxiv.org/abs/2510.08338) (v3, HTML) ·
[PyMC Labs post](https://www.pymc-labs.com/blog-posts/AI-based-Customer-Research) ·
[official repository](https://github.com/pymc-labs/semantic-similarity-rating) · coverage cited in section 1.
Read on 2 December 2026.
