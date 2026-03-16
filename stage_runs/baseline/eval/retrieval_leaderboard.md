# Retrieval Leaderboard

## Overall @ 5

| mode | recall_at_k | mrr | ndcg_at_k |
| --- | ---: | ---: | ---: |
| hybrid_reranked | 0.5228 | 0.6412 | 0.5488 |
| bm25 | 0.4866 | 0.5614 | 0.4646 |
| graph | 0.4289 | 0.5278 | 0.4381 |
| graph_hybrid | 0.4352 | 0.5277 | 0.4233 |
| hybrid | 0.3874 | 0.4535 | 0.3571 |
| dense_reranked | 0.2412 | 0.3018 | 0.2377 |
| dense | 0.2044 | 0.2516 | 0.1982 |

## Overall @ 10

| mode | recall_at_k | mrr | ndcg_at_k |
| --- | ---: | ---: | ---: |
| hybrid_reranked | 0.6263 | 0.6412 | 0.5707 |
| bm25 | 0.6066 | 0.5614 | 0.5169 |
| graph | 0.4701 | 0.5278 | 0.4503 |
| graph_hybrid | 0.5653 | 0.5277 | 0.4793 |
| hybrid | 0.5688 | 0.4535 | 0.4330 |
| dense_reranked | 0.2880 | 0.3018 | 0.2500 |
| dense | 0.2714 | 0.2516 | 0.2206 |

## Query Type: author

### @ 5

| mode | recall_at_k | mrr | ndcg_at_k |
| --- | ---: | ---: | ---: |
| bm25 | 0.8083 | 0.8750 | 0.8097 |
| graph | 0.8333 | 0.8667 | 0.8281 |
| graph_hybrid | 0.7383 | 0.7389 | 0.6877 |
| hybrid_reranked | 0.8250 | 0.7238 | 0.7224 |
| hybrid | 0.6567 | 0.4521 | 0.4724 |
| dense | 0.0000 | 0.0000 | 0.0000 |
| dense_reranked | 0.0000 | 0.0000 | 0.0000 |

### @ 10

| mode | recall_at_k | mrr | ndcg_at_k |
| --- | ---: | ---: | ---: |
| bm25 | 0.8917 | 0.8750 | 0.8483 |
| graph | 0.8500 | 0.8667 | 0.8310 |
| graph_hybrid | 0.8667 | 0.7389 | 0.7438 |
| hybrid_reranked | 0.9333 | 0.7238 | 0.7651 |
| hybrid | 0.8583 | 0.4521 | 0.5597 |
| dense | 0.0000 | 0.0000 | 0.0000 |
| dense_reranked | 0.0000 | 0.0000 | 0.0000 |

## Query Type: category

### @ 5

| mode | recall_at_k | mrr | ndcg_at_k |
| --- | ---: | ---: | ---: |
| hybrid_reranked | 0.3974 | 0.8167 | 0.6783 |
| bm25 | 0.2587 | 0.5344 | 0.3138 |
| graph | 0.2343 | 0.4621 | 0.3213 |
| graph_hybrid | 0.1991 | 0.3593 | 0.2235 |
| hybrid | 0.1819 | 0.2675 | 0.1675 |
| dense_reranked | 0.0889 | 0.2046 | 0.1106 |
| dense | 0.0253 | 0.0829 | 0.0385 |

### @ 10

| mode | recall_at_k | mrr | ndcg_at_k |
| --- | ---: | ---: | ---: |
| hybrid_reranked | 0.4877 | 0.8167 | 0.6154 |
| bm25 | 0.3690 | 0.5344 | 0.3934 |
| graph | 0.2994 | 0.4621 | 0.3392 |
| graph_hybrid | 0.3392 | 0.3593 | 0.3094 |
| hybrid | 0.3613 | 0.2675 | 0.2763 |
| dense_reranked | 0.1007 | 0.2046 | 0.1152 |
| dense | 0.0272 | 0.0829 | 0.0417 |

## Query Type: concept

### @ 5

| mode | recall_at_k | mrr | ndcg_at_k |
| --- | ---: | ---: | ---: |
| hybrid_reranked | 0.3942 | 0.5172 | 0.3844 |
| bm25 | 0.4432 | 0.4728 | 0.3859 |
| graph_hybrid | 0.3861 | 0.4554 | 0.3518 |
| graph | 0.3375 | 0.4333 | 0.3311 |
| hybrid | 0.3319 | 0.4051 | 0.2966 |
| dense_reranked | 0.2267 | 0.2932 | 0.2095 |
| dense | 0.2156 | 0.2390 | 0.1767 |

### @ 10

| mode | recall_at_k | mrr | ndcg_at_k |
| --- | ---: | ---: | ---: |
| hybrid_reranked | 0.5228 | 0.5172 | 0.4377 |
| bm25 | 0.5927 | 0.4728 | 0.4439 |
| graph_hybrid | 0.5129 | 0.4554 | 0.4037 |
| graph | 0.3738 | 0.4333 | 0.3423 |
| hybrid | 0.5057 | 0.4051 | 0.3700 |
| dense_reranked | 0.2750 | 0.2932 | 0.2302 |
| dense | 0.3103 | 0.2390 | 0.2157 |

## Query Type: lexical_seed

### @ 5

| mode | recall_at_k | mrr | ndcg_at_k |
| --- | ---: | ---: | ---: |
| hybrid_reranked | 0.8500 | 0.6750 | 0.7196 |
| bm25 | 0.7000 | 0.6500 | 0.6565 |
| graph_hybrid | 0.7000 | 0.6488 | 0.6565 |
| graph | 0.7000 | 0.6417 | 0.6565 |
| hybrid | 0.6500 | 0.6302 | 0.6215 |
| dense_reranked | 0.6500 | 0.5396 | 0.5631 |
| dense | 0.5500 | 0.5014 | 0.5031 |

### @ 10

| mode | recall_at_k | mrr | ndcg_at_k |
| --- | ---: | ---: | ---: |
| hybrid_reranked | 0.8500 | 0.6750 | 0.7196 |
| bm25 | 0.7500 | 0.6500 | 0.6744 |
| graph_hybrid | 0.7500 | 0.6488 | 0.6732 |
| graph | 0.7000 | 0.6417 | 0.6565 |
| hybrid | 0.8000 | 0.6302 | 0.6677 |
| dense_reranked | 0.7000 | 0.5396 | 0.5789 |
| dense | 0.6500 | 0.5014 | 0.5359 |

## Query Type: method

### @ 5

| mode | recall_at_k | mrr | ndcg_at_k |
| --- | ---: | ---: | ---: |
| hybrid_reranked | 0.4963 | 1.0000 | 0.8355 |
| hybrid | 0.3324 | 0.9000 | 0.5458 |
| graph_hybrid | 0.3381 | 0.8583 | 0.5196 |
| dense_reranked | 0.2952 | 0.7750 | 0.5617 |
| dense | 0.2532 | 0.7143 | 0.4921 |
| bm25 | 0.3163 | 0.6310 | 0.4023 |
| graph | 0.2805 | 0.6100 | 0.3776 |

### @ 10

| mode | recall_at_k | mrr | ndcg_at_k |
| --- | ---: | ---: | ---: |
| hybrid_reranked | 0.6725 | 1.0000 | 0.8263 |
| hybrid | 0.5371 | 0.9000 | 0.5799 |
| graph_hybrid | 0.5214 | 0.8583 | 0.5725 |
| dense_reranked | 0.3465 | 0.7750 | 0.5021 |
| dense | 0.3465 | 0.7143 | 0.4748 |
| bm25 | 0.4857 | 0.6310 | 0.4659 |
| graph | 0.4343 | 0.6100 | 0.4238 |

## Query Type: method_concept

### @ 5

| mode | recall_at_k | mrr | ndcg_at_k |
| --- | ---: | ---: | ---: |
| hybrid_reranked | 0.3472 | 0.4757 | 0.3418 |
| hybrid | 0.1667 | 0.3418 | 0.1855 |
| graph_hybrid | 0.2083 | 0.3406 | 0.2044 |
| bm25 | 0.3333 | 0.3215 | 0.2659 |
| graph | 0.2083 | 0.2870 | 0.2044 |
| dense_reranked | 0.2431 | 0.2188 | 0.1748 |
| dense | 0.1713 | 0.2130 | 0.1488 |

### @ 10

| mode | recall_at_k | mrr | ndcg_at_k |
| --- | ---: | ---: | ---: |
| hybrid_reranked | 0.4514 | 0.4757 | 0.3763 |
| hybrid | 0.3889 | 0.3418 | 0.2845 |
| graph_hybrid | 0.4306 | 0.3406 | 0.2985 |
| bm25 | 0.4583 | 0.3215 | 0.3152 |
| graph | 0.2500 | 0.2870 | 0.2198 |
| dense_reranked | 0.4097 | 0.2188 | 0.2322 |
| dense | 0.2431 | 0.2130 | 0.1739 |

