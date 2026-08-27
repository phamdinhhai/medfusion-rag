# M5 Demo Checklist

## Five stable live-demo queries

| # | Scenario | Query | Expected route | Status |
|---:|---|---|---|---|
| 1 | Text QA | What is the treatment for pneumonia? | text_search | READY |
| 2 | Disease-specific image search | Find chest xray images with pneumonia | image_search with disease rerank | READY |
| 3 | Concept/CUI image search | Find ROCO concept images with C0041618 | image_search_text_concept_filter | READY |
| 4 | Multi-hop image-to-text | For this chest X-ray, first retrieve the matching image and then use its linked report to determine whether pleural effusion is described. | image_search -> linked_text -> text_search_multihop | READY |
| 5 | Circuit breaker | What is the weather and stock price in Tokyo tomorrow? | out_of_domain, 0 tool calls | READY |

## Deliverables still needed for final M5

- Record short backup demo video from Streamlit.
- Prepare final report with M1-M5 sections and ablation table.
- Prepare slide deck with architecture, datasets, metrics, demos, and limitations.
- Include citations screenshots / retrieval examples from reports.