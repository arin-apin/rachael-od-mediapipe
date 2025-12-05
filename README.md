# Rachael Object Detection Training App

Plataforma profesional y completa para entrenamiento de modelos de detección de objetos usando MediaPipe Model Maker con interfaz web Gradio.

## Características Principales

### 🎯 Validación de Dataset
- Validación automática de datasets en formato PASCAL VOC
- Soporte para estructuras de carpetas flexibles (data/Annotations, images/annotations, JPEGImages/Annotations)
- Verificación exhaustiva de:
  - Coincidencia imagen-anotación
  - Estructura XML de anotaciones
  - Validez de bounding boxes
  - Estadísticas detalladas del dataset
- Visualización de muestras del dataset
- Detección y reporte de problemas comunes

### 🔄 Data Augmentation
- **Transformaciones geométricas:**
  - Flip horizontal
  - Flip vertical
  - Flip horizontal y vertical combinado

- **Transformaciones de color:**
  - Aumento de brillo (configurable)
  - Reducción de brillo/oscurecimiento (configurable)

- **Características avanzadas:**
  - Ajuste automático de bounding boxes tras cada transformación
  - Validación permisiva con clamping inteligente
  - Generación automática de XMLs para imágenes aumentadas
  - Vista previa en tiempo real de transformaciones
  - Preservación de la estructura PASCAL VOC

### 🚀 Entrenamiento
- **Modelos soportados:**
  - MobileNetV2_I320
  - MobileNetV2
  - MobileNetMultiAVG
  - MobileNetMultiAVG_I384

- **Configuración flexible:**
  - Número de épocas personalizable
  - Batch size ajustable
  - Learning rate configurable
  - Cuantización opcional (float32, float16, int8)

- **Monitoreo en tiempo real:**
  - Progreso detallado paso a paso
  - Validación de datos durante entrenamiento
  - Registro completo de métricas
  - Guardado automático de eventos TensorBoard
  - Generación de gráficas de entrenamiento

- **Gestión de modelos:**
  - Guardado automático con timestamp
  - Exportación en múltiples formatos (float32, float16, int8)
  - Almacenamiento estructurado en carpeta `models/`
  - Guardado de métricas y configuración

### 📊 Análisis de Métricas
- Visualización interactiva de:
  - Pérdidas (training y validation)
  - Precisión y recall
  - mAP (mean Average Precision)
  - Estadísticas por clase
- Exportación de gráficas
- Comparación entre modelos
- Análisis de eventos TensorBoard

### 🔧 Cuantización de Modelos
- **Float16:** Reducción de tamaño sin pérdida significativa de precisión
- **INT8:** Optimización máxima para dispositivos edge
- Cuantización post-entrenamiento
- Soporte para múltiples formatos simultáneos

### 🔍 Inferencia
- **Inferencia individual:**
  - Carga de imagen única
  - Ajuste de threshold de confianza
  - Visualización de detecciones con bounding boxes
  - Información detallada de cada detección

- **Inferencia por lotes:**
  - Procesamiento de múltiples imágenes
  - Galería de resultados
  - Vista detallada de cada imagen
  - Estadísticas agregadas

- **Gestión de modelos:**
  - Selección de modelo entrenado
  - Selección de versión cuantizada
  - Listado automático de modelos disponibles

### 🌐 Interfaz Multiidioma
- Soporte para español e inglés
- Detección automática del idioma del sistema
- Interfaz completamente traducida

### ⚙️ Optimizaciones
- Soporte GPU con gestión automática de memoria
- Prevención de OOM (Out Of Memory)
- Procesamiento eficiente de imágenes
- Caché de modelos en memoria

## Requisitos del Sistema

### Hardware
- **GPU (recomendado):** NVIDIA con soporte CUDA
- **RAM:** Mínimo 8GB, recomendado 16GB+
- **Disco:** 2GB+ libres para modelos y datasets

### Software
- Python 3.8+
- CUDA y cuDNN (para soporte GPU)
- Ver `requirements.txt` para dependencias específicas

## Instalación

### Opción 1: Instalación Local

```bash
# Clonar el repositorio
git clone <repository-url>
cd rachael-od-mediapipe

# Crear entorno virtual
python3 -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate

# Instalar dependencias
pip install -r requirements.txt
```

### Opción 2: Docker (Recomendado para GPU)

```bash
# Construir imagen
docker-compose build

# Iniciar contenedor
docker-compose up
```

El Dockerfile está optimizado para usar la imagen base de NVIDIA TensorFlow con soporte GPU completo.

## Uso

### Iniciar la aplicación

```bash
python training_app.py
```

La interfaz web se abrirá automáticamente en `http://localhost:7860`

### Flujo de trabajo típico

#### 1. Preparar Dataset
Crear un archivo ZIP con estructura PASCAL VOC:
```
dataset.zip
├── images/           (o data/, JPEGImages/)
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── annotations/      (o Annotations/)
    ├── image1.xml
    ├── image2.xml
    └── ...
```

Formato XML de anotaciones (PASCAL VOC):
```xml
<annotation>
    <filename>image1.jpg</filename>
    <size>
        <width>640</width>
        <height>480</height>
        <depth>3</depth>
    </size>
    <object>
        <name>clase</name>
        <bndbox>
            <xmin>100</xmin>
            <ymin>150</ymin>
            <xmax>300</xmax>
            <ymax>400</ymax>
        </bndbox>
    </object>
</annotation>
```

#### 2. Validar Dataset
1. Ir a la pestaña "Validación de Dataset"
2. Subir el archivo ZIP
3. Click en "Validar Dataset"
4. Revisar estadísticas y corregir errores si es necesario

#### 3. Data Augmentation (Opcional)
1. Ir a la pestaña "Data Augmentation"
2. Seleccionar transformaciones deseadas:
   - Flip horizontal/vertical
   - Ajustar brillo (0-100%)
3. Click en "Aplicar Augmentation"
4. Descargar el dataset aumentado

#### 4. Entrenar Modelo
1. Ir a la pestaña "Entrenamiento"
2. Configurar parámetros:
   - Seleccionar modelo base
   - Número de épocas (default: 40)
   - Batch size (default: 8)
   - Learning rate (default: 0.001)
   - Habilitar cuantización si se desea
3. Click en "Iniciar Entrenamiento"
4. Monitorear progreso en tiempo real

#### 5. Analizar Métricas
1. Ir a la pestaña "Métricas"
2. Seleccionar modelo entrenado
3. Visualizar gráficas de rendimiento
4. Analizar métricas por clase

#### 6. Realizar Inferencia
1. Ir a la pestaña "Inferencia"
2. Seleccionar modelo y versión
3. Subir imagen(es)
4. Ajustar threshold de confianza
5. Visualizar detecciones

## Estructura del Proyecto

```
rachael-od-mediapipe/
├── training_app.py          # Aplicación principal
├── requirements.txt         # Dependencias Python
├── Dockerfile              # Configuración Docker
├── docker-compose.yml      # Orquestación Docker
├── README.md              # Este archivo
├── models/                # Modelos entrenados (generado)
│   └── modelname_YYYYMMDD_HHMMSS/
│       ├── model.tflite
│       ├── model_float16.tflite
│       ├── model_int8.tflite
│       ├── metrics.json
│       └── training_config.json
├── data/                  # Datasets temporales (generado)
└── temp/                  # Archivos temporales (generado)
```

## Formato de Dataset

La aplicación soporta múltiples estructuras de carpetas PASCAL VOC:

### Estructura MediaPipe (preferida)
```
dataset/
├── data/              # Imágenes
└── Annotations/       # XMLs
```

### Estructura PASCAL VOC clásica
```
dataset/
├── JPEGImages/        # Imágenes
└── Annotations/       # XMLs
```

### Estructura genérica
```
dataset/
├── images/            # Imágenes
└── annotations/       # XMLs
```

**Importante:** Los nombres de archivo deben coincidir (sin extensión):
- `image1.jpg` → `image1.xml`
- `photo_001.png` → `photo_001.xml`

## Modelos Disponibles

| Modelo | Tamaño Input | Velocidad | Precisión | Uso Recomendado |
|--------|--------------|-----------|-----------|-----------------|
| MobileNetV2_I320 | 320x320 | Rápido | Media | Detección en tiempo real |
| MobileNetV2 | 256x256 | Muy Rápido | Media-Baja | Dispositivos limitados |
| MobileNetMultiAVG | 256x256 | Rápido | Media-Alta | Balance velocidad/precisión |
| MobileNetMultiAVG_I384 | 384x384 | Medio | Alta | Máxima precisión |

## Cuantización

### Float32 (Default)
- Máxima precisión
- Mayor tamaño de archivo
- Sin pérdida de calidad

### Float16
- 50% reducción de tamaño
- Pérdida mínima de precisión (~0.5%)
- Compatible con la mayoría de hardware

### INT8
- 75% reducción de tamaño
- Pérdida de precisión (1-3%)
- Optimizado para dispositivos edge (Android, iOS, Raspberry Pi)
- Requiere dataset de calibración

## Métricas de Evaluación

La aplicación calcula y visualiza:

- **Loss:** Pérdida durante entrenamiento y validación
- **Precision:** Proporción de detecciones correctas
- **Recall:** Proporción de objetos detectados
- **mAP (mean Average Precision):** Métrica estándar en Object Detection
- **Estadísticas por clase:** Análisis individual de cada categoría

## Solución de Problemas

### GPU no detectada
```bash
# Verificar instalación CUDA
nvidia-smi

# Verificar TensorFlow ve la GPU
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### Error de memoria (OOM)
- Reducir batch_size
- Reducir tamaño de dataset
- Usar modelo más pequeño (MobileNetV2)
- Habilitar memory growth (ya configurado por defecto)

### Dataset no válido
- Verificar estructura de carpetas
- Asegurar coincidencia de nombres archivo-anotación
- Validar formato XML de anotaciones
- Revisar que bounding boxes estén dentro de límites de imagen

### Inferencia lenta
- Usar versión cuantizada (int8)
- Verificar que se está usando GPU
- Reducir resolución de imágenes de entrada
- Usar modelo más pequeño

## Características Técnicas

### Validación de Bounding Boxes
La aplicación implementa un sistema de validación permisivo:
- **Clamping automático:** Ajusta boxes que se salen de la imagen
- **Validación de área mínima:** Mantiene boxes con al menos 1 píxel de área
- **Corrección de coordenadas:** Asegura xmin < xmax e ymin < ymax
- **Preservación máxima:** Mantiene todo lo posible de cada box

### Augmentation Inteligente
- Transformaciones aplicadas directamente sobre arrays numpy
- Ajuste automático de coordenadas de bounding boxes
- Generación de XMLs con formato válido
- Preservación de metadatos de imagen

### Gestión de Memoria
- Memory growth habilitado para GPU
- Liberación automática de recursos
- Caché inteligente de modelos
- Limpieza de archivos temporales

## Licencia

[Especificar licencia]

## Contribuciones

[Especificar proceso de contribución]

## Soporte

Para reportar problemas o solicitar características:
- Crear issue en el repositorio
- Contactar a [email/contacto]

## Changelog

### Version 1.0.0
- Interfaz web completa con Gradio
- Validación de datasets PASCAL VOC
- Data augmentation con 5 transformaciones
- Entrenamiento con 4 modelos base
- Cuantización float16/int8
- Inferencia individual y por lotes
- Análisis de métricas con visualizaciones
- Soporte multiidioma (ES/EN)
- Optimización GPU automática

## Créditos

Desarrollado con:
- MediaPipe Model Maker
- TensorFlow 2.x
- Gradio
- OpenCV
- NumPy

---

Para más información, consultar la documentación oficial de [MediaPipe](https://developers.google.com/mediapipe) y [MediaPipe Model Maker](https://developers.google.com/mediapipe/solutions/model_maker).
