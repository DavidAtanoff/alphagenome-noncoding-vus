# Next Steps for a High School Student Researcher

**Project:** `alphagenome-noncoding-vus` — a computational study of non-coding genetic variants in inherited cardiomyopathy/arrhythmia and inherited retinal dystrophies.  
**Audience:** a high school student with basic Python/Rust knowledge who directed this research with AI agents.  
**Important:** this is a **computational research hypothesis project**, not a medical test, diagnosis, or treatment. You are a student researcher, not a clinician or genetic counselor. Never present yourself as a doctor, geneticist, or medical professional, and never give medical advice.

---

## 1. First, make the project honest and easy to explain

Before you share the project, make sure you can explain every important step in your own words:

1. **The question:** Can AlphaGenome Atlas and AlphaGenome 2 tell apart known pathogenic non-coding variants from rare benign controls in two disease domains, and can they prioritize unresolved variants of uncertain significance (VUS)?
2. **Why calibration matters:** A model that gives high scores to everything is not useful. You first tested known pathogenic (P/LP) vs rare benign (B/LB) variants. Then you used the calibrated scores to rank VUS.
3. **What "non-coding" means:** The variant is outside the protein-coding instructions. It may affect splicing (how RNA pieces are joined), RNA levels, or regulatory DNA.
4. **What the result says:** The strongest signals are splice-region VUS and some near-splice variants. AlphaGenome scores the likely splicing effect and direction. Most shortlisted variants (19/20) were predicted to reduce function (loss-of-function); one retinal USH2A variant was called uncertain.
5. **What the result does not say:** A model score is not a diagnosis. The calibration set is small. The liver control scored almost as well as the heart control, so heart-specificity was not proven. No wet-lab experiment was done. Drug ideas are weak hypotheses with clear caveats.
6. **What AI did:** AI agents helped write code, query public APIs, and generate drafts. You chose the questions, checked outputs, proofread the report, and are responsible for the final claims. Say this clearly when asked. Never pretend you did wet-lab experiments or wrote every line alone.

**Practical tip:** Keep a short research notebook (a `NOTES.md` or paper notebook) with dates, what you asked the AI, what you changed, what you checked, and what you did not verify. This is your evidence that you did real critical thinking.

---

## 2. Publish the clean repository on GitHub

Use this repository root. It has no API keys and no personal files.

### 2.1 Check the repository before publishing

Do these checks in Git Bash or a terminal:

```bash
grep -R -E "AIzaSy[0-9A-Za-z_-]{30,}" . || echo "No API key strings found"
find . -name "*.env" -o -name "*secret*" -o -name "*credential*"
python -m py_compile run_all.py src/*.py
```

- Confirm `data/` is under 100 MB: `du -sh data`.
- Confirm `README.md` has the medical and research disclaimer.
- Read `CITATION.cff`, `LICENSE`, and `README.md` before publishing.
- Do not commit your AlphaGenome API key. Use an environment variable locally: `export ALPHA_GENOME_API_KEY="your-key"`.

### 2.2 Create the GitHub repository

1. Sign in to GitHub and click **New repository**.
2. Name it something clear, for example `alphagenome-noncoding-vus`.
3. Choose **Public**. Do **not** initialize with a README because this repository already has one.
4. On your computer, run:

```bash
git init
git add .
git commit -m "Initial public release: calibrated non-coding VUS analysis in cardiomyopathy/arrhythmia and retinal dystrophy"
git branch -M main
git remote add origin https://github.com/DavidAtanoff/alphagenome-noncoding-vus.git
git push -u origin main
```

5. On GitHub, check that no secret appears in the repository. If you ever accidentally upload a key, delete the key in Google Cloud immediately and do not just delete the file.

### 2.3 Add a license and citation file

- For code: **MIT License** is simple and common.
- For your written report and figures: consider **CC BY 4.0** so others can reuse with credit. You can state both in `README.md`.
- Keep a `CITATION.cff` file so GitHub shows a "Cite this repository" button. Include your name (or a pen name if you prefer) and the release date.

### 2.4 Mint a free Zenodo DOI

A DOI is a permanent identifier for your project.

1. Go to <https://zenodo.org> and sign in with GitHub.
2. Go to **Settings → GitHub** and turn on the repository you want to archive.
3. On GitHub, create a release: **Releases → Draft a new release**, tag it `v1.0.0`, add a short description, and publish it.
4. Return to Zenodo. The release should appear under **Upload / GitHub**. Wait for the archive to finish.
5. Zenodo gives you a **DOI** (looks like `10.5281/zenodo.XXXXXXX`). Copy it into `README.md` and `CITATION.cff`.
6. Add a badge to the top of `README.md` if you want, for example:

```markdown
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
```

7. For a later update, make a new GitHub release (for example `v1.1.0`) and Zenodo will create a new version DOI. The concept DOI always points to the newest version.

**Note:** Zenodo and GitHub are free for public research projects. Check their current terms and storage limits before uploading very large data. Keep the repository lean. In the badge example above, replace `10.5281/zenodo.XXXXXXX` with the DOI minted for v1.0.0.

---

## 3. Use this for science competitions and college applications

### 3.1 What competitions fit this work

Check the **current official rules** for every competition. Rules on eligibility, team size, AI use, and deadlines change.

| Opportunity | Best fit | What to prepare |
|---|---|---|
| **Regeneron ISEF** (International Science and Engineering Fair) | Usually requires qualifying through an affiliated regional/local science fair | A complete research poster, abstract, and a clear methods section. Computational biology/health sciences category may fit, but check your fair's rules. You likely need a local fair first. |
| **Regeneron Science Talent Search (STS)** | US high school seniors; research report | A rigorous written report with clear question, methods, results, limitations, and your own role. Check eligibility and school nomination rules. |
| **Junior Science and Humanities Symposium (JSHS)** | US high school students in STEM; regional events | A short oral presentation plus written report. Practice explaining calibration and limitations clearly. Check regional deadlines. |
| **Local/state science fairs** | High school students | Great stepping stone for ISEF. Ask your science teacher about affiliated fairs. |
| **College admissions / honors programs / ROTC and service academy applications** | All high school students | A public GitHub/Zenodo project, a concise research summary, and honest recommendation letters from teachers/mentors. |

For **West Point, ROTC scholarships, and elite engineering programs**: research helps show initiative and analytical skills, but admissions also look at grades, physical fitness, leadership, character, and interviews. Do not exaggerate the project or imply it is clinically useful. Present it as a learning project in computational biology and responsible AI use.

### 3.2 How to frame the work honestly

Use language like this:

> "I led a computational research project that tested whether AlphaGenome Atlas and AlphaGenome 2 can distinguish known pathogenic non-coding variants from rare benign controls, then ranked ClinVar variants of uncertain significance in two disease areas. I designed the comparison, directed AI coding agents to build a reproducible pipeline, checked the outputs, and wrote the analysis. The model separates the calibration controls, but the liver control performed similarly to the heart control, so I report that cell-type specificity was not demonstrated. No experiments were done, and the drug leads are weak hypotheses, not medical claims."

Good phrases:

- "computational prioritization"
- "hypothesis-generating"
- "calibration benchmark"
- "reproducible pipeline with public data"
- "I verified..." / "I could not verify..."

Avoid phrases like:

- "I discovered a cure/treatment"
- "I diagnosed..."
- "This proves..."
- "I did laboratory experiments" (unless you actually did them with a mentor)
- "As an AI researcher/doctor/geneticist..." (you are a high school student)

### 3.3 How to talk about using AI agents

Judges and admissions officers may ask: **"What did you do yourself?"** Have a clear, honest answer:

- You chose the research question and the two disease domains.
- You decided that a calibration benchmark had to come first.
- You directed the AI to query ClinVar, gnomAD, AlphaGenome Atlas/2, OpenTargets, HPO, and PubMed.
- You reviewed outputs, caught problems (for example coding variants hiding in non-coding records, inflated literature counts, and the liver control matching the heart control), and asked for fixes.
- You are responsible for every claim in the report and can explain each panel and number.
- The code was written with AI assistance and is open for anyone to inspect.

Demonstrate your own understanding:

- Explain what AUROC and PR-AUC mean in plain words: how well the score separates pathogenic from benign controls.
- Explain why a calibration set must use rare benign controls, not common variants.
- Explain why the liver comparison is important: if a liver cell model sees the same splicing effect, the effect is probably not heart-specific.
- Show one bug you caught and how you verified the fix.

If a competition requires an AI-use disclosure, write it clearly and check the current policy. Keep your prompt/verification notes.

---

## 4. Reach out to university labs and clinicians

**Goal:** ask for feedback or mentorship, and suggest experimental minigene validation. A minigene is a small artificial DNA construct used to test whether a variant changes RNA splicing. It is a standard research assay, not a clinical test.

### 4.1 Rules before you email

- Never contact patients or families.
- Never send any personal or identifiable health information.
- Never ask a clinician to diagnose or advise on a real person.
- Write from your own email account and use your real name and school.
- Keep emails short (150–250 words), specific, and humble.
- Examples of appropriate groups include academic genetics labs (for example, the Broad Institute, Stanford University, or university medical centers) and pediatric genetics or ophthalmology clinics. Do not ask for patient information or lab access in a first email.
- Do not attach huge files. Link to your public GitHub/Zenodo page.
- Expect no reply. One polite follow-up after 7–10 days is enough.
- Ask for guidance, not for free labor. Say clearly that you are a high school student.

### 4.2 Template: academic genetics lab

**Subject:** High school computational project on non-coding VUS — request for feedback on minigene follow-up

Dear Dr. [Recipient Last Name],

My name is David Atanoff, and I am a high school student interested in computational genetics. I recently completed a small, open-source project using Google DeepMind's AlphaGenome Atlas and AlphaGenome 2 to prioritize non-coding ClinVar variants of uncertain significance (VUS) in inherited cardiomyopathy/arrhythmia and inherited retinal dystrophies. I started with a pathogenic-vs-rare-benign calibration set, then ranked VUS using Atlas AVI and live AlphaGenome 2 tracks, and checked rarity, phenotype, and PubMed novelty.

The project is available here: https://github.com/DavidAtanoff/alphagenome-noncoding-vus. It is a computational hypothesis-generating study only. I did not do any wet-lab work, and I clearly report that the heart-vs-liver specificity was not demonstrated in my small calibration set.

I am writing to ask for brief feedback on whether a small subset of the near-splice and deep-intronic VUS would be reasonable candidates for a minigene splicing assay, and what limitations I should consider. I am not asking for patient data or clinical interpretation. If you have a graduate student or postdoc who might be willing to give 15 minutes of feedback, I would be very grateful.

Thank you for your time and for the public data and tools your community shares.

Sincerely,  
David Atanoff  
https://github.com/DavidAtanoff/alphagenome-noncoding-vus

### 4.3 Template: clinician or genetic counselor (no patient questions)

**Subject:** Request for feedback on a computational high school project (no patient questions)

Dear Dr. [Recipient Last Name],

My name is David Atanoff, a high school student learning computational genetics. I built a reproducible pipeline that compares AlphaGenome Atlas and AlphaGenome 2 predictions for rare non-coding ClinVar VUS in cardiomyopathy/arrhythmia and retinal dystrophy genes. The work is open-source at https://github.com/DavidAtanoff/alphagenome-noncoding-vus and is explicitly not clinical advice or a diagnostic tool.

I am trying to understand how computational predictions like these are useful — and not useful — to genetics teams. Could you share any general feedback on how researchers should communicate limitations, or on what a student should read to understand splicing assays and variant interpretation? I am not asking about any patient or asking for medical advice.

Thank you for your time.

Sincerely,  
David Atanoff  
https://github.com/DavidAtanoff/alphagenome-noncoding-vus

### 4.4 Template: teacher or science fair mentor

**Subject:** High school computational biology project — feedback on competition category

Dear Teacher or Mentor,

Thank you for your help with my project. I have published a computational study on non-coding VUS using AlphaGenome Atlas/2 at https://github.com/DavidAtanoff/alphagenome-noncoding-vus. It includes a calibration benchmark, a shortlist of candidates in two disease areas, and a clear limitations section.

Could you help me decide whether this fits a computational biology or health sciences category at [fair/competition], and review my abstract for any overclaiming? I want to be clear that this is computational, hypothesis-generating work and that AI tools assisted with coding and analysis.

Thank you,  
David Atanoff

---

## 5. Concrete follow-up experiments (only with a mentor)

You cannot do these alone at home. They are examples to discuss with a lab:

1. **Minigene splicing assay:** clone the variant and flanking intron/exon sequence into a reporter, run RT-PCR, and measure whether the RNA product changes. Good candidates: near-splice VUS (for example LMNA c.1488+5G>T, MYBPC3 c.2413+5G>C, KCNQ1 c.604+5G>A, PKP2 c.1840-6G>A) and deep-intronic ABCA4 VUS.
2. **Patient RNA / RT-PCR:** only in a clinical or research lab with proper consent and ethics approval. You should not handle patient data.
3. **iPSC-derived retinal organoids or cardiomyocytes:** high-resource; usually a multi-year lab project.
4. **Antisense oligonucleotide (ASO) tests:** experimental; not a treatment. Do not suggest patients use any ASO.

A realistic high school contribution is to prepare a clean candidate table, run a small reporter assay under supervision, and help analyze results.

---

## 6. Ethical and safety guardrails

Read these rules often:

1. **No medical advice.** Never tell anyone what a variant means for their health, pregnancy, or treatment. Always say: "This is a research hypothesis, not a diagnosis. Please consult a certified genetic counselor or doctor."
2. **Never contact patients or families.** Do not post in patient forums asking for samples or personal stories. Do not use patient genetic data without formal consent and ethics approval.
3. **Protect privacy.** Do not share names, birth dates, medical records, or identifiable family information. Your project uses public, de-identified aggregate data only.
4. **Do not claim credentials you do not have.** You are a high school student. Do not call yourself a doctor, geneticist, clinician, or "AI researcher" in a way that implies professional authority.
5. **Disclose AI use honestly.** Follow competition, school, and journal rules. Keep records of prompts, edits, and verification.
6. **Respect API and data terms.** AlphaGenome outputs are for non-commercial research and not clinical use. Do not use them to train models. Follow ClinVar, gnomAD, OpenTargets, ChEMBL, DGIdb, HPO, and PubMed terms.
7. **Keep your API key secret.** Never put keys in code, notebooks, screenshots, or GitHub. If a key leaks, revoke it immediately.
8. **Report limitations.** Small sample size, weak cell-type specificity, no wet-lab validation, literature search limits, and drug-direction caveats must stay visible. Do not hide negative results.
9. **Do not overstate drug ideas.** Your report lists weak hypotheses with serious caveats. Never suggest someone take or stop a medicine based on this project.
10. **Follow school and lab safety rules.** Any wet-lab work needs teacher supervision, safety training, and approval. Human-subjects work needs IRB/ethics review.

---

## 7. A simple 6-week plan

| Week | Task |
|---|---|
| 1 | Read `README.md` and your own code. Write a one-page plain-language summary without looking at the report. |
| 2 | Check the repository, confirm license/CITATION.cff, push to GitHub, check no secrets. |
| 3 | Make a Zenodo release and add the DOI. Make a 5-slide presentation: question, calibration, shortlist, limitations. |
| 4 | Practice a 3-minute explanation for judges: why calibration first, what failed (liver control), what the near-splice VUS are. Prepare for questions about AI. |
| 5 | Send 3–5 respectful emails to local university labs or your science teacher. Ask for feedback, not lab access. |
| 6 | Apply to a local fair/JSHS or refine for STS/college portfolio. Update the README with feedback and new limitations. |

**Final rule:** Your reputation is built on honesty. A careful, small, honest project with clear limitations is much stronger than an exaggerated claim. Be proud of the work, explain it simply, and let the data speak.
