# Vision model results (MobileNetV3-Small, PlantVillage tomato)

Generated: 2026-10-28

- Classes: 10
- Validation images: 3628
- Validation accuracy: 0.9741
- Domain-shift accuracy: NOT RUN

## Per class

| class | precision | recall | f1 | n |
|---|---|---|---|---|
| Tomato___Bacterial_spot | 0.988 | 0.993 | 0.991 | 425 |
| Tomato___Early_blight | 0.983 | 0.890 | 0.934 | 200 |
| Tomato___Late_blight | 0.962 | 0.997 | 0.979 | 381 |
| Tomato___Leaf_Mold | 1.000 | 0.947 | 0.973 | 190 |
| Tomato___Septoria_leaf_spot | 0.975 | 0.972 | 0.973 | 354 |
| Tomato___Spider_mites Two-spotted_spider_mite | 0.971 | 0.913 | 0.942 | 335 |
| Tomato___Target_Spot | 0.875 | 0.950 | 0.911 | 280 |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | 0.999 | 0.997 | 0.998 | 1071 |
| Tomato___Tomato_mosaic_virus | 1.000 | 0.973 | 0.986 | 74 |
| Tomato___healthy | 0.958 | 1.000 | 0.978 | 318 |

## Limitations

- Validation is a random split of the same dataset. PlantVillage has multiple photos of the same leaf, so this is an upper bound, not field accuracy.
- Lab-style images on plain backgrounds. Real tower images will differ (lighting, background, angle).
- No external domain-shift test has been run unless stated above.