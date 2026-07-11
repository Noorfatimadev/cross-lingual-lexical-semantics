# Task B Summary

## B1: Train-language transfer matrix (Krippendorff alpha)
| train\dev | de | en | es | no | ru | zh |
|---|---|---|---|---|---|---|
| de | 0.5483 | 0.5222 | 0.3122 | 0.3492 | 0.3940 | 0.4745 |
| en | 0.0032 | 0.5321 | 0.3225 | 0.3400 | 0.1858 | 0.5998 |
| es | 0.2400 | 0.3099 | 0.4675 | 0.3500 | 0.3278 | 0.4744 |
| zh | -0.0220 | 0.1067 | -0.0381 | 0.1230 | -0.0109 | 0.4079 |

## B2 vs Best B1 on Norwegian
| setup | no alpha | no accuracy |
|---|---|---|
| B1 best (es) | 0.3500 | 0.6813 |
| B2 multilingual (b2_train_en_de_es) | 0.4601 | 0.6516 |

## Auto conclusions
- B2 improved Norwegian alpha over best single-source B1.
- Best B1 source language for Norwegian: `es`.
