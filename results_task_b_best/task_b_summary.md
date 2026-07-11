# Task B Summary

## B1: Train-language transfer matrix (Krippendorff alpha)
| train\dev | de | en | es | no | ru | zh |
|---|---|---|---|---|---|---|
| de | 0.6538 | 0.5907 | 0.4097 | 0.4820 | 0.4238 | 0.4994 |
| en | 0.2526 | 0.5638 | 0.4999 | 0.4801 | 0.1849 | 0.6148 |
| es | 0.4590 | 0.4947 | 0.6146 | 0.4688 | 0.4096 | 0.3959 |
| zh | 0.4232 | 0.5166 | 0.3897 | 0.3695 | 0.3015 | 0.3415 |

## B2 vs Best B1 on Norwegian
| setup | no alpha | no accuracy |
|---|---|---|
| B1 best (de) | 0.4820 | 0.6822 |
| B2 multilingual (b2_train_en_de_es) | 0.5684 | 0.6950 |

## Auto conclusions
- B2 improved Norwegian alpha over best single-source B1.
- Best B1 source language for Norwegian: `de`.
