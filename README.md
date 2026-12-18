# Clasificación de escenas con una CNN en PyTorch (Intel Image Classification)

Red neuronal convolucional entrenada desde cero en PyTorch para clasificar imágenes de escenas naturales en seis clases: buildings, forest, glacier, mountain, sea y street. El entrenamiento usa aumento de datos con `torchvision.transforms` y la evaluación se hace sobre imágenes sin aumento.

## Dataset
[Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification/) (Kaggle): 14 034 imágenes de entrenamiento y 3000 de prueba, en color y de 150 × 150 píxeles. Las imágenes no se incluyen en el repositorio; el notebook localiza automáticamente las carpetas `seg_train` y `seg_test`.

## Contenido
- `Sprint2_Lab4_Entreno1.ipynb`: notebook completo y ejecutado (Kaggle, GPU).

## Método
- Aumento de datos (solo en entrenamiento): `RandomResizedCrop`, `RandomHorizontalFlip`, `RandomRotation(15)`, `ColorJitter`, `RandomGrayscale(p=0.1)` y traslación con `RandomAffine`, encadenados con `transforms.Compose`.
- Evaluación sin aumento: `Resize(150, 150)` + `ToTensor` + `Normalize`.
- `ImageFolder` + `DataLoader` con `batch_size=4` y `shuffle=True`.
- CNN: 3 bloques Conv2d (16, 32, 64 filtros, kernel 3, padding 1) + ReLU + MaxPool 2×2 → Flatten (64 × 18 × 18 = 20 736) → Linear(128) + Dropout(0,3) → Linear(6).
- `CrossEntropyLoss`, Adam (`lr=0.0001`, `weight_decay=1e-4`), 30 épocas.

## Resultados (conjunto de prueba, sin aumento)
| Métrica | Valor |
|---|---|
| Accuracy | 0,838 |
| F1 macro | 0,839 |

La clase forest es la más fácil (F1 0,97). Las confusiones principales son street → buildings y mountain ↔ glacier.

## Ejecución
```bash
pip install torch torchvision matplotlib scikit-learn
```
Descargar el dataset de Kaggle, descomprimirlo y ajustar `DATA_DIR` en el notebook (en Kaggle basta con añadir el dataset como input).
