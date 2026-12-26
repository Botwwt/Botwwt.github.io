# Wentao Wang's academic homepage

The academic pages use an al-folio layout on Jekyll and deploy to GitHub Pages. The repository also hosts the independent `/analysis/`, `/rtu/`, and `/SAMU_GPU/` projects.

## Editing content

- `_data/profile.yml`: bilingual biography, 2027 Ph.D. entry information, education labels, research interests, news, experience, awards, and service.
- `_data/research.yml`: shared bilingual research directions, descriptions, and filter labels. The order is brain-inspired/online learning, foundation models/multimodal learning, then reinforcement learning/agents.
- `_data/publications.yml`: shared publication records for the homepage and full publication pages. `selected: false` excludes a paper from the Selected filter, but the default All view includes every paper. Keep submitted / accepted / published states distinct.
- `_pages/about.md` and `_pages/about_zh.md`: English and Chinese homepage routes.
- `_pages/publications.md` and `_pages/publications_zh.md`: full publication routes.
- `_layouts/academic.html`, `_includes/academic-*.html`, `assets/css/academic.css`, and `assets/js/academic.js`: shared templates, theme switching, and responsive styling. The Roboto font is served from the repository.
- `files/Wentao_Wang_CV.pdf`: downloadable English academic CV. Its editable LaTeX source and original portrait are in the same directory; run `tectonic Wentao_Wang_CV.tex` or run `xelatex Wentao_Wang_CV.tex` twice from `files/` to rebuild it. The source uses the standard `article` class and Latin Modern fonts. It groups publications by research direction, then by publication status. Keep all eleven publication records, authorship roles, five research experiences, award names, and publication statuses aligned with the homepage. Render and inspect every PDF page before replacing the download.
- `files/Wentao_Wang_CV_LaTeX.zip`: source bundle containing the matching `.tex`, original portrait, and compilation instructions. The English CV is three A4 pages.

The profile uses **2027年入学直博生 / incoming Ph.D. student (2027 entry)** at Peking University, as requested by the owner, and keeps the undergraduate graduation date as **June 2027 (expected)**. GPA and weighted average come from the latest CV, and major rank is **7/99**. LinearARD is **accepted to NeurIPS 2026 (CCF-A)**. First-author, co-first-author, and student-first-author papers use two authorship levels in both the homepage and CV: **Wentao Wang** and his precise role appear in the primary line; a lighter **with / 合作者** line lists every other author. Second-author and later collaborative papers (YOTO, Decision-Making Survey, VisAlloc, PASB) use the full official byline in its original order, with Wentao in bold at his actual position and a separate, muted role label. The original author lists remain unchanged in the YAML. LinearARD and EVERA mark Wentao with an asterisk for equal contribution; the shared legend explains asterisks and advisor-first daggers. Mentorship and presentation speaker fields retain their separate attribution.

Publication sections follow explicit `publication_status`, independently of research direction and authorship. **Published & Accepted (5):** Global Credit Assignment, LinearARD, CoopLLM-Cache, MC-TRCM, and Decision-Making Survey. **Preprints (5):** EVERA, SPARC, YOTO, VisAlloc, and PASB. **Under Review (1):** CAADRL (major revision). Both languages and both website publication views share this order; the CV uses the same statuses within each research direction. Global Credit Assignment stays first; LinearARD and EVERA remain co-first-author papers. `student_first` is reserved for CoopLLM-Cache; the survey remains third author with an advisor listed first. Featured retains the same **9 papers** and now shows status counts **5 / 3 / 1**; All shows **11 papers**, with counts **5 / 5 / 1**. Never infer acceptance from an arXiv link, journal section, or author role.

Each paper has `research_areas` and a short label, used by the three homepage research cards, paper tags, and an independent topic filter. Brain-inspired/online learning comes first and maps to Global Credit Assignment and SPARC. Foundation models/multimodal learning maps to LinearARD, SPARC, YOTO, VisAlloc, and MC-TRCM (multimodal representation learning). Reinforcement learning/agents maps to EVERA, CoopLLM-Cache, Decision-Making Survey, PASB, and CAADRL. SPARC bridges architecture and online learning; it appears once in the bibliography and in both relevant research cards. Topic filtering intersects with Featured, updates status counts, and hides empty sections. Clicking a paper link restores any filtered-out target, including when its hash is unchanged.

The three-page CV starts with education, a compact three-direction research overview with clickable paper references, research experience, and honors. Its bibliography has prominent direction headings: **I Brain-Inspired & Online Learning** ([B1] Global Credit Assignment, [B2] SPARC), **II Foundation Models & Multimodal Learning** ([F1] LinearARD, [F2] MC-TRCM, [F3] YOTO, [F4] VisAlloc), and **III Reinforcement Learning, Self-Evolution & Agents** ([R1] CoopLLM-Cache, [R2] Decision-Making Survey, [R3] EVERA, [R4] PASB, [R5] CAADRL). Each direction has separate Published & Accepted, Preprints, and Under Review subheadings where applicable. SPARC is listed once and cross-referenced in both relevant overview directions. Complete publication entries stay on one page; service, skills, and coursework follow the third research group on the final page. Publication descriptions, author order and role labels, statuses, journal metrics, and BAAI speaker attribution are preserved. Publication text remains 10 pt with 12 pt leading. Every website paper supplies an original figure and thumbnail; all cards use the same 180 × 120 figure area. Email, Scholar, and GitHub use matching icon links.

## Design references

The navigation, right-aligned profile, news table, bibliography rows, and theme colors are adapted from [al-folio v0.16.3](https://github.com/alshedivat/al-folio/tree/v0.16.3) using the existing bilingual YAML data. See [the al-folio MIT license](LICENSE-al-folio.txt) and [the Roboto Open Font License](../assets/fonts/OFL-Roboto.txt).

The CV's clear section hierarchy and numbered bibliography entries take structural inspiration from [Chelsea Finn's public academic CV](https://ai.stanford.edu/~cbfinn/_files/cv.pdf). The three research groups and nested publication-status headings are tailored to Wentao's work; no biographical or publication content is copied from that reference.

## Verification and deployment

The main branch automatically builds and deploys via `.github/workflows/`. Before publishing changes, check both languages and both publication routes, local links and anchors, status separation (5 / 5 / 1), combined topic/Featured filters (11 All / 9 Featured), brain-first research cards, all 11 images, keyboard focus, and narrow mobile screens. The page remains readable with JavaScript disabled. Verify the GitHub Pages build and deployed page after each push.

Optional `talks` in a publication record appear beneath that paper on both homepages and publication pages. The Global Credit Assignment record includes Guozhang Chen's June 13, 2026 BAAI Conference talk, with the [official agenda](https://2026.baai.ac.cn/schedule), [conference recap](https://hub.baai.ac.cn/view/55652), and [replay](https://event.baai.ac.cn/live/1033).

The BAAI talk preview uses [the official recap's photograph](https://simg.baai.ac.cn/hub-detail/60e8e3654e49d551e4d330e0198a26641781842825210.webp). Clicking the image opens the official forum replay.

Journal Impact Factors display their metric year and link to the publisher's source. The 2025 values, verified in November 2026, are COMST **50.6** ([IEEE title list](https://open.ieee.org/wp-content/uploads/IEEE-Title-List-September-2026-CAPES.pdf#page=1)), TMC **8.8** ([IEEE Computer Society](https://www.computer.org/csdl/journal/tm/)), and Applied Intelligence **3.5** ([Springer Nature](https://link.springer.com/journal/10489)).

CCF ranks in publication metadata are displayed as badges. IEEE Transactions on Mobile Computing is marked **CCF-A** on the homepage and in the CV, following the [CCF computer networks journal directory](https://www.ccf.org.cn/Academic_Evaluation/CN/).

The ESI Highly Cited Paper (Top 1%) designation for the Decision-Making survey was confirmed by the site owner on November 28, 2026. Its public ESI record was not independently located during this update.

MC-TRCM uses the architecture diagram (Figure 2) from the final ICONIP 2026 submission package, rendered from `figures/mctrcm_architecture_new.pdf`. The original manuscript figure is preserved without alteration.

The PASB preview uses the overview diagram (Figure 1), cropped from page 2 of the [arXiv v5 manuscript](https://arxiv.org/pdf/2607.10526v5#page=2).

The VisAlloc preview uses the comparison diagram (Figure 1), cropped from page 2 of the [arXiv v1 manuscript](https://arxiv.org/pdf/2611.25069v1#page=2).

The YOTO preview uses the failure-head examples (Figure 2), cropped from page 6 of the [arXiv v1 manuscript](https://arxiv.org/pdf/2611.28100v1#page=6). This paper has no equal-contribution or advisor-first annotation in its author list.

The SPARC preview uses the owner's updated architecture diagram (Figure 2), rendered from `E:/ICLR 2026/SPARC_IJCAI_2027/figs/fig2_architecture.pdf` (December 20, 2026). It shows the SPARC layer alongside RTRL and full BPTT training, and replaces the older arXiv screenshot. The full figure is preserved without cropping; the thumbnail uses the same 180 × 120 display area as the other papers. SPARC remains listed as an [arXiv preprint](https://arxiv.org/abs/2609.39082), with Wentao as first author.

The Dalian University of Technology emblem is a transparent PNG from [the university logo resource page](https://www.urongda.com/logos/4121010141).

EVERA is listed as an arXiv preprint (2026), with Wentao and Junming Liu marked as equal contributors, verified on page 1 of [arXiv v2](https://arxiv.org/pdf/2612.35248v2#page=1). Its preview is Figure 2, cropped from page 4 of that public version. It uses the existing co-first role layout and starts the Preprints section. Existing author metadata and the four conventional bylines remain unchanged. Publication text in the CV is set at 10 pt with 12 pt leading.
