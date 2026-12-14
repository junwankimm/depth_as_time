# References added on 2026-12-02 (ACL version)

Each entry was checked against a live lookup, not written from memory. Title and author list come from the arXiv abstract page metadata (`citation_title` and `citation_author` tags; arXiv exact-title search). The venue comes from the official venue record. Where the published author list differs from arXiv, the venue version is used: Men et al. (Findings ACL 2025) and Sanchez et al. (PMLR).

DBLP could not be used because it sits behind an Anubis bot check, and the arXiv export API returns 403 from this cluster. For three ICLR 2018/2020 papers, OpenReview API v1 returned nothing, so their venue follows the authors' arXiv comment.

| Key | Area | Venue used | Verification |
| --- | --- | --- | --- |
| austin2021d3pm | discrete diffusion | NeurIPS 2021 | arXiv 2107.03006; title in proceedings.neurips.cc/paper_files/paper/2021 listing (hash 958c5305…) |
| lou2024sedd | discrete diffusion | ICML 2024, PMLR 235:32819–32848 | arXiv 2310.16834; https://proceedings.mlr.press/v235/lou24a.html |
| sahoo2024mdlm | masked diffusion LM | NeurIPS 2024 | arXiv 2406.07524; Crossref DOI 10.52202/079017-4135 |
| shi2024md4 | masked diffusion | NeurIPS 2024 | arXiv 2406.04329; Crossref DOI 10.52202/079017-3277 |
| nie2025llada | large diffusion LM | NeurIPS 2025 | arXiv 2502.09992; Crossref DOI 10.52202/085713-1689 |
| li2022diffusionlm | continuous diffusion LM | NeurIPS 2022 | arXiv 2205.14217; Crossref DOI 10.52202/068431-0313 |
| dieleman2022cdcd | continuous diffusion LM | arXiv | https://arxiv.org/abs/2211.15089 (no Crossref or venue record found) |
| gulrajani2023plaid | continuous diffusion LM | NeurIPS 2023 | arXiv 2305.18619; Crossref DOI 10.52202/075280-0730 |
| song2023consistency | few-step distillation | ICML 2023, PMLR 202:32211–32252 | arXiv 2303.01469; https://proceedings.mlr.press/v202/song23a.html |
| frans2025shortcut | few-step distillation | ICLR 2025 | arXiv 2410.12557; OpenReview OlzB6LnXcS (venue "ICLR 2025 Oral") |
| boffi2025flowmap | flow maps | NeurIPS 2025 | arXiv 2505.18825; Crossref DOI 10.52202/085713-1121 |
| deschenaux2025sdtt | language distillation | ICLR 2025 | arXiv 2410.21035; OpenReview uZ5K4HeNwd ("ICLR 2025 Poster") |
| nostalgebraist2020logitlens | logit lens | LessWrong 2020 | https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens (page title, author nostalgebraist, posted 2020-08-31) |
| geva2022ffn | interpretability | EMNLP 2022 | ACL Anthology 2022.emnlp-main.3 (BibTeX fetched); DOI 10.18653/v1/2022.emnlp-main.3 |
| jastrzebski2018iterative | iterative inference | ICLR 2018 | arXiv 1710.04773 (comment: "Published in ICLR 2018") |
| lad2024stages | stages of inference | arXiv | arXiv 2406.19384; OpenReview shows only an ICML 2024 workshop, so the arXiv version is cited |
| elbayad2020depth | early exit | ICLR 2020 | arXiv 1910.10073 (comment: "Published as a conference paper at ICLR 2020") |
| schuster2022calm | early exit | NeurIPS 2022 | arXiv 2207.07061; Crossref DOI 10.52202/068431-1269 |
| elhoushi2024layerskip | early exit | ACL 2024 | ACL Anthology 2024.acl-long.681 (BibTeX fetched); DOI 10.18653/v1/2024.acl-long.681 |
| men2025shortgpt | layer redundancy | Findings of ACL 2025 | ACL Anthology 2025.findings-acl.1035 (BibTeX fetched); DOI 10.18653/v1/2025.findings-acl.1035 |
| gromov2025unreasonable | layer redundancy | ICLR 2025 | arXiv 2403.17887; OpenReview ngmEcEer8a ("ICLR 2025 Poster") |
| li2023contrastive | contrastive decoding | ACL 2023 | ACL Anthology 2023.acl-long.687 (BibTeX fetched); DOI 10.18653/v1/2023.acl-long.687 |
| ho2022cfg | classifier-free guidance | arXiv 2022 (short version at a NeurIPS 2021 workshop) | https://arxiv.org/abs/2207.12598 |
| sanchez2024cfg | CFG for language models | ICML 2024, PMLR 235:43197–43234 | arXiv 2306.17806; https://proceedings.mlr.press/v235/sanchez24a.html |
| takase2023lessons | parameter sharing | SustaiNLP 2023 | ACL Anthology 2023.sustainlp-1.5 (BibTeX fetched); DOI 10.18653/v1/2023.sustainlp-1.5 |
| bae2025relaxed | recursive sharing | ICLR 2025 | arXiv 2410.20672; OpenReview WwpYSOkkCt ("ICLR 2025 Poster") |
| giannou2023looped | looped transformers | ICML 2023, PMLR 202:11398–11442 | arXiv 2301.13196; https://proceedings.mlr.press/v202/giannou23a.html |
| pillutla2021mauve | evaluation | NeurIPS 2021 | arXiv 2102.01454; title in NeurIPS 2021 proceedings listing (hash 260c2432…) |
| holtzman2020curious | evaluation, degeneration | ICLR 2020 | arXiv 1904.09751 (comment: "Published in ICLR 2020") |
| zheng2025masked | evaluation, low-entropy GenPPL | ICLR 2025 | arXiv 2409.02908; OpenReview CTC7CmirNr ("ICLR 2025 Poster") |

Dropped: none of the candidates failed verification. Two pre-existing entries (hu2026elf, qiu2026elfpd) remain in the .bib but are not cited, so BibTeX omits them.
