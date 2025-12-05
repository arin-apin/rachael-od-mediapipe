#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Rachael Object Detection Training App
======================================
Aplicación unificada para entrenamiento de modelos de detección de objetos
usando MediaPipe Model Maker con interfaz web Gradio.
"""

import gradio as gr
import os
import tempfile
import shutil
import json
import zipfile
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import io
import base64
from PIL import Image
import tensorflow as tf
import numpy as np
import cv2
import threading
import time
import locale
from pathlib import Path
import xml.etree.ElementTree as ET
import traceback
import sys
import re

# MediaPipe imports
import mediapipe as mp
from mediapipe_model_maker import object_detector
from mediapipe_model_maker import quantization
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.get_logger().setLevel('ERROR')

# Configure GPU memory growth to prevent OOM
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Enable memory growth for all GPUs
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU memory growth enabled for {len(gpus)} GPU(s)")
    except RuntimeError as e:
        print(f"⚠️ Could not enable GPU memory growth: {e}")

# ============================================================================
# GLOBAL CONFIGURATION
# ============================================================================

SUPPORTED_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}
SUPPORTED_MODELS = {
    'MobileNetV2_I320': object_detector.SupportedModels.MOBILENET_V2_I320,
    'MobileNetV2': object_detector.SupportedModels.MOBILENET_V2,
    'MobileNetMultiAVG': object_detector.SupportedModels.MOBILENET_MULTI_AVG,
    'MobileNetMultiAVG_I384': object_detector.SupportedModels.MOBILENET_MULTI_AVG_I384,
}

# Global state variables
current_dataset_path = None
current_model = None
training_history = None
class_names = []
current_metrics = None  # Para almacenar métricas de evaluación
current_train_data = None  # Para cuantización int8

# ============================================================================
# TRAINING PROGRESS CAPTURER
# ============================================================================

class GradioLogCapturer:
    """
    Captura la salida de stdout durante el entrenamiento y actualiza
    la barra de progreso de Gradio en tiempo real.
    """
    def __init__(self, progress_callback, total_epochs):
        """
        Args:
            progress_callback: función progress() de Gradio
            total_epochs: número total de épocas del entrenamiento
        """
        self.original_stdout = sys.stdout
        self.progress_callback = progress_callback
        self.total_epochs = total_epochs
        self.current_epoch = 0
        self.epoch_start_time = None
        self.training_start_time = time.time()
        self.epoch_times = []

        # Regex patterns para capturar diferentes formatos de salida
        # Patrón para: Epoch 46/80
        self.epoch_pattern = re.compile(r'Epoch\s+(\d+)/(\d+)', re.IGNORECASE)

        # Patrón para métricas: loss: 0.4108 - cls_loss: 0.2542 - etc.
        self.metrics_pattern = re.compile(
            r'(total_loss|cls_loss|box_loss|model_loss|val_total_loss|val_cls_loss|val_box_loss|val_model_loss):\s*([\d.]+)'
        )

        self.current_metrics = {}
        self.buffer = ""

    def write(self, text):
        """Sobrescribe sys.stdout.write para capturar la salida"""
        # Escribir en la terminal original
        self.original_stdout.write(text)
        self.original_stdout.flush()

        # Añadir al buffer para procesar líneas completas
        self.buffer += text

        # Procesar si tenemos una línea completa
        if '\n' in self.buffer or '\r' in self.buffer:
            self._process_line(self.buffer)
            self.buffer = ""

    def _process_line(self, line):
        """Procesa una línea de salida y actualiza el progreso"""
        # Buscar información de época
        epoch_match = self.epoch_pattern.search(line)
        if epoch_match:
            current = int(epoch_match.group(1))
            total = int(epoch_match.group(2))

            # Si es una nueva época, registrar el tiempo
            if current != self.current_epoch:
                if self.epoch_start_time is not None:
                    epoch_duration = time.time() - self.epoch_start_time
                    self.epoch_times.append(epoch_duration)

                self.current_epoch = current
                self.epoch_start_time = time.time()

            self.total_epochs = total  # Actualizar por si acaso

        # Buscar métricas
        metrics_matches = self.metrics_pattern.findall(line)
        if metrics_matches:
            for metric_name, metric_value in metrics_matches:
                self.current_metrics[metric_name] = float(metric_value)

        # Actualizar barra de progreso si tenemos información de época
        if self.current_epoch > 0:
            self._update_progress()

    def _update_progress(self):
        """Actualiza la barra de progreso de Gradio con información detallada"""
        if self.total_epochs == 0:
            return

        # Calcular progreso
        progress_value = self.current_epoch / self.total_epochs

        # Calcular ETA (tiempo estimado restante)
        eta_str = ""
        if len(self.epoch_times) >= 2:  # Necesitamos al menos 2 épocas para estimar
            avg_time_per_epoch = sum(self.epoch_times) / len(self.epoch_times)
            remaining_epochs = self.total_epochs - self.current_epoch
            eta_seconds = avg_time_per_epoch * remaining_epochs

            # Formatear ETA
            if eta_seconds >= 3600:
                hours = int(eta_seconds // 3600)
                minutes = int((eta_seconds % 3600) // 60)
                eta_str = f" - ETA: {hours}h {minutes}m"
            elif eta_seconds >= 60:
                minutes = int(eta_seconds // 60)
                seconds = int(eta_seconds % 60)
                eta_str = f" - ETA: {minutes}m {seconds}s"
            else:
                eta_str = f" - ETA: {int(eta_seconds)}s"

        # Construir mensaje de progreso
        progress_msg = f"Epoch {self.current_epoch}/{self.total_epochs}"

        # Añadir métricas si están disponibles
        if self.current_metrics:
            metrics_parts = []

            # Orden de métricas para mostrar
            metric_order = [
                'total_loss', 'cls_loss', 'box_loss', 'model_loss',
                'val_total_loss', 'val_cls_loss', 'val_box_loss', 'val_model_loss'
            ]

            for metric in metric_order:
                if metric in self.current_metrics:
                    value = self.current_metrics[metric]
                    metrics_parts.append(f"{metric}: {value:.4f}")

            if metrics_parts:
                progress_msg += " - " + " - ".join(metrics_parts)

        # Añadir ETA
        progress_msg += eta_str

        # Actualizar barra de progreso de Gradio
        self.progress_callback(progress_value, desc=progress_msg)

    def flush(self):
        """Flush del stdout original"""
        self.original_stdout.flush()

    def __enter__(self):
        """Context manager entry"""
        sys.stdout = self
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - restaurar stdout"""
        sys.stdout = self.original_stdout
        return False

# ============================================================================
# LANGUAGE SUPPORT
# ============================================================================

def detect_language():
    """Detect user language from system locale"""
    try:
        system_locale = locale.getdefaultlocale()[0]
        if system_locale and system_locale.startswith('en'):
            return 'en'
        return 'es'
    except:
        return 'es'

TRANSLATIONS = {
    'es': {
        'title': '🎯 Entrenador de Object Detection - MediaPipe',
        'subtitle': 'Plataforma profesional para entrenamiento de modelos de detección de objetos',
        'dataset_tab': 'Validación de Dataset',
        'augmentation_tab': 'Data Augmentation',
        'training_tab': 'Entrenamiento',
        'inference_tab': 'Inferencia',
        'upload_dataset': 'Subir Dataset (ZIP con formato PASCAL VOC)',
        'validate_button': 'Validar Dataset',
        'augment_button': 'Aplicar Augmentation',
        'model_selection': 'Selección de Modelo',
        'epochs_label': 'Épocas',
        'batch_size_label': 'Batch Size',
        'start_training': 'Iniciar Entrenamiento',
        'upload_image': 'Subir Imagen para Inferencia',
        'predict_button': 'Detectar Objetos',
        'gpu_status': 'Estado GPU:',
    },
    'en': {
        'title': '🎯 Object Detection Trainer - MediaPipe',
        'subtitle': 'Professional platform for object detection model training',
        'dataset_tab': 'Dataset Validation',
        'augmentation_tab': 'Data Augmentation',
        'training_tab': 'Training',
        'inference_tab': 'Inference',
        'upload_dataset': 'Upload Dataset (ZIP with PASCAL VOC format)',
        'validate_button': 'Validate Dataset',
        'augment_button': 'Apply Augmentation',
        'model_selection': 'Model Selection',
        'epochs_label': 'Epochs',
        'batch_size_label': 'Batch Size',
        'start_training': 'Start Training',
        'upload_image': 'Upload Image for Inference',
        'predict_button': 'Detect Objects',
        'gpu_status': 'GPU Status:',
    }
}

current_lang = detect_language()
def t(key):
    return TRANSLATIONS[current_lang].get(key, key)

# ============================================================================
# DATA AUGMENTATION UTILITIES
# ============================================================================

def validate_and_clamp_box(box, image_width=None, image_height=None):
    """
    Valida y corrige un bounding box usando clamping/clipping permisivo.

    Filosofía: "Cortar solo lo que sobra, mantener todo lo que se pueda"
    - Si el box se sale 1 píxel -> Cortar ese píxel, mantener el resto
    - Si es pequeño -> Mantenerlo siempre que tenga al menos 1 píxel de área

    Args:
        box: diccionario con 'xmin', 'xmax', 'ymin', 'ymax' (coordenadas normalizadas 0-1)
        image_width: ancho de la imagen en píxeles (opcional, para cálculo preciso)
        image_height: alto de la imagen en píxeles (opcional, para cálculo preciso)

    Returns:
        box validado y corregido, o None SOLO si es completamente inválido (área = 0)
    """
    # PASO 1: Clamping/Clipping - Cortar solo lo que sobra
    # Asegurar que las coordenadas estén en el rango [0, 1]
    xmin = max(0.0, min(1.0, box['xmin']))
    xmax = max(0.0, min(1.0, box['xmax']))
    ymin = max(0.0, min(1.0, box['ymin']))
    ymax = max(0.0, min(1.0, box['ymax']))

    # PASO 2: Validar que xmin < xmax y ymin < ymax
    # Rechazar SOLO si las coordenadas están invertidas o son iguales
    if xmin >= xmax or ymin >= ymax:
        return None

    # PASO 3: Calcular área en píxeles (si tenemos las dimensiones)
    # Mantener el box si tiene AL MENOS 1 píxel de área
    if image_width is not None and image_height is not None:
        width_px = (xmax - xmin) * image_width
        height_px = (ymax - ymin) * image_height
        area_px = width_px * height_px

        # Rechazar SOLO si el área es menor a 1 píxel cuadrado
        if area_px < 1.0:
            return None
    else:
        # Sin dimensiones de imagen, usar umbral mínimo muy permisivo
        # Equivalente a ~1 píxel en una imagen de 1000x1000
        width = xmax - xmin
        height = ymax - ymin
        min_dimension = 0.000001  # Muy permisivo: 0.0001% del tamaño

        if width < min_dimension or height < min_dimension:
            return None

    # PASO 4: Retornar el box con coordenadas clamped
    validated_box = box.copy()
    validated_box['xmin'] = xmin
    validated_box['xmax'] = xmax
    validated_box['ymin'] = ymin
    validated_box['ymax'] = ymax

    return validated_box


def flip_horizontal_image_and_boxes(image, boxes):
    """
    Aplica flip horizontal a una imagen y ajusta las coordenadas de los bounding boxes.

    Args:
        image: numpy array de la imagen (H, W, C)
        boxes: lista de diccionarios con 'xmin', 'xmax', 'ymin', 'ymax' (coordenadas normalizadas 0-1)

    Returns:
        imagen flipada y boxes ajustados (solo los válidos)
    """
    # Flip horizontal de la imagen
    flipped_image = cv2.flip(image, 1)  # 1 = flip horizontal

    # Obtener dimensiones de la imagen
    height, width = image.shape[:2]

    # Ajustar coordenadas de los boxes
    flipped_boxes = []
    for box in boxes:
        # Para flip horizontal: nuevo_x = 1 - viejo_x
        # IMPORTANTE: intercambiar xmin y xmax correctamente
        new_box = box.copy()
        new_xmin = 1.0 - box['xmax']  # El antiguo xmax se convierte en el nuevo xmin
        new_xmax = 1.0 - box['xmin']  # El antiguo xmin se convierte en el nuevo xmax
        new_box['xmin'] = new_xmin
        new_box['xmax'] = new_xmax
        # ymin y ymax no cambian

        # Validar y corregir el box (con dimensiones para validación precisa)
        validated_box = validate_and_clamp_box(new_box, width, height)
        if validated_box is not None:
            flipped_boxes.append(validated_box)

    return flipped_image, flipped_boxes


def flip_vertical_image_and_boxes(image, boxes):
    """
    Aplica flip vertical a una imagen y ajusta las coordenadas de los bounding boxes.

    Args:
        image: numpy array de la imagen (H, W, C)
        boxes: lista de diccionarios con 'xmin', 'xmax', 'ymin', 'ymax' (coordenadas normalizadas 0-1)

    Returns:
        imagen flipada y boxes ajustados (solo los válidos)
    """
    # Flip vertical de la imagen
    flipped_image = cv2.flip(image, 0)  # 0 = flip vertical

    # Obtener dimensiones de la imagen
    height, width = image.shape[:2]

    # Ajustar coordenadas de los boxes
    flipped_boxes = []
    for box in boxes:
        # Para flip vertical: nuevo_y = 1 - viejo_y
        # IMPORTANTE: intercambiar ymin y ymax correctamente
        new_box = box.copy()
        new_ymin = 1.0 - box['ymax']  # El antiguo ymax se convierte en el nuevo ymin
        new_ymax = 1.0 - box['ymin']  # El antiguo ymin se convierte en el nuevo ymax
        new_box['ymin'] = new_ymin
        new_box['ymax'] = new_ymax
        # xmin y xmax no cambian

        # Validar y corregir el box (con dimensiones para validación precisa)
        validated_box = validate_and_clamp_box(new_box, width, height)
        if validated_box is not None:
            flipped_boxes.append(validated_box)

    return flipped_image, flipped_boxes


def flip_both_image_and_boxes(image, boxes):
    """
    Aplica flip horizontal y vertical a una imagen y ajusta las coordenadas de los bounding boxes.

    Args:
        image: numpy array de la imagen (H, W, C)
        boxes: lista de diccionarios con 'xmin', 'xmax', 'ymin', 'ymax' (coordenadas normalizadas 0-1)

    Returns:
        imagen flipada y boxes ajustados (solo los válidos)
    """
    # Flip horizontal y vertical de la imagen
    flipped_image = cv2.flip(image, -1)  # -1 = flip both

    # Obtener dimensiones de la imagen
    height, width = image.shape[:2]

    # Ajustar coordenadas de los boxes
    flipped_boxes = []
    for box in boxes:
        # Para flip ambos: aplicar transformación en X e Y
        # IMPORTANTE: intercambiar correctamente tanto x como y
        new_box = box.copy()
        new_xmin = 1.0 - box['xmax']  # El antiguo xmax se convierte en el nuevo xmin
        new_xmax = 1.0 - box['xmin']  # El antiguo xmin se convierte en el nuevo xmax
        new_ymin = 1.0 - box['ymax']  # El antiguo ymax se convierte en el nuevo ymin
        new_ymax = 1.0 - box['ymin']  # El antiguo ymin se convierte en el nuevo ymax
        new_box['xmin'] = new_xmin
        new_box['xmax'] = new_xmax
        new_box['ymin'] = new_ymin
        new_box['ymax'] = new_ymax

        # Validar y corregir el box (con dimensiones para validación precisa)
        validated_box = validate_and_clamp_box(new_box, width, height)
        if validated_box is not None:
            flipped_boxes.append(validated_box)

    return flipped_image, flipped_boxes


def brighten_image_and_boxes(image, boxes, brightness_percent):
    """
    Aumenta el brillo de una imagen. Los bounding boxes no cambian.

    Args:
        image: numpy array de la imagen (H, W, C)
        boxes: lista de diccionarios con 'xmin', 'xmax', 'ymin', 'ymax' (coordenadas normalizadas 0-1)
        brightness_percent: porcentaje de aumento de brillo (0-100)

    Returns:
        imagen con brillo aumentado y boxes sin cambios
    """
    # Convertir a float para evitar overflow
    image_float = image.astype(np.float32)

    # Calcular el factor de brillo (brightness_percent% de aumento)
    brightness_factor = 1.0 + (brightness_percent / 100.0)

    # Aplicar el brillo
    brightened = image_float * brightness_factor

    # Clip para mantener valores en rango válido [0, 255]
    brightened = np.clip(brightened, 0, 255).astype(np.uint8)

    # Los bounding boxes no cambian con el ajuste de brillo
    return brightened, boxes


def darken_image_and_boxes(image, boxes, darkness_percent):
    """
    Reduce el brillo de una imagen. Los bounding boxes no cambian.

    Args:
        image: numpy array de la imagen (H, W, C)
        boxes: lista de diccionarios con 'xmin', 'xmax', 'ymin', 'ymax' (coordenadas normalizadas 0-1)
        darkness_percent: porcentaje de reducción de brillo (0-100)

    Returns:
        imagen con brillo reducido y boxes sin cambios
    """
    # Convertir a float para evitar underflow
    image_float = image.astype(np.float32)

    # Calcular el factor de oscuridad (darkness_percent% de reducción)
    darkness_factor = 1.0 - (darkness_percent / 100.0)

    # Aplicar la oscuridad
    darkened = image_float * darkness_factor

    # Clip para mantener valores en rango válido [0, 255]
    darkened = np.clip(darkened, 0, 255).astype(np.uint8)

    # Los bounding boxes no cambian con el ajuste de brillo
    return darkened, boxes


def parse_pascal_voc_xml(xml_path):
    """
    Parse PASCAL VOC XML annotation file.

    Returns:
        dict con 'filename', 'width', 'height', 'objects' (lista de boxes con clase)
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find('size')
    width = int(size.find('width').text)
    height = int(size.find('height').text)
    filename = root.find('filename').text

    objects = []
    for obj in root.findall('object'):
        class_name = obj.find('name').text
        bbox = obj.find('bndbox')

        # Coordenadas en píxeles
        xmin_px = float(bbox.find('xmin').text)
        ymin_px = float(bbox.find('ymin').text)
        xmax_px = float(bbox.find('xmax').text)
        ymax_px = float(bbox.find('ymax').text)

        # Normalizar a [0, 1]
        xmin = xmin_px / width
        ymin = ymin_px / height
        xmax = xmax_px / width
        ymax = ymax_px / height

        objects.append({
            'class': class_name,
            'xmin': xmin,
            'ymin': ymin,
            'xmax': xmax,
            'ymax': ymax
        })

    return {
        'filename': filename,
        'width': width,
        'height': height,
        'objects': objects
    }


def create_pascal_voc_xml(annotation_data, output_path):
    """
    Crea un archivo XML en formato PASCAL VOC.

    Args:
        annotation_data: dict con 'filename', 'width', 'height', 'objects'
        output_path: ruta donde guardar el XML
    """
    root = ET.Element('annotation')

    # Filename
    filename_elem = ET.SubElement(root, 'filename')
    filename_elem.text = annotation_data['filename']

    # Size
    size = ET.SubElement(root, 'size')
    width_elem = ET.SubElement(size, 'width')
    width_elem.text = str(annotation_data['width'])
    height_elem = ET.SubElement(size, 'height')
    height_elem.text = str(annotation_data['height'])
    depth_elem = ET.SubElement(size, 'depth')
    depth_elem.text = '3'

    # Objects
    for obj in annotation_data['objects']:
        object_elem = ET.SubElement(root, 'object')

        name_elem = ET.SubElement(object_elem, 'name')
        name_elem.text = obj['class']

        bndbox = ET.SubElement(object_elem, 'bndbox')

        # Convertir coordenadas normalizadas a píxeles
        xmin_px = int(obj['xmin'] * annotation_data['width'])
        ymin_px = int(obj['ymin'] * annotation_data['height'])
        xmax_px = int(obj['xmax'] * annotation_data['width'])
        ymax_px = int(obj['ymax'] * annotation_data['height'])

        xmin_elem = ET.SubElement(bndbox, 'xmin')
        xmin_elem.text = str(xmin_px)
        ymin_elem = ET.SubElement(bndbox, 'ymin')
        ymin_elem.text = str(ymin_px)
        xmax_elem = ET.SubElement(bndbox, 'xmax')
        xmax_elem.text = str(xmax_px)
        ymax_elem = ET.SubElement(bndbox, 'ymax')
        ymax_elem.text = str(ymax_px)

    # Escribir archivo
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(output_path, encoding='utf-8', xml_declaration=True)


def apply_data_augmentation(dataset_path, flip_horizontal=True, flip_vertical=True, flip_both=False,
                            brighten_percent=0, darken_percent=0):
    """
    Aplica data augmentation al dataset creando copias aumentadas.

    Args:
        dataset_path: ruta al dataset en formato PASCAL VOC
        flip_horizontal: si aplicar flip horizontal
        flip_vertical: si aplicar flip vertical
        flip_both: si aplicar flip horizontal y vertical juntos
        brighten_percent: porcentaje de aumento de brillo (0-100)
        darken_percent: porcentaje de reducción de brillo (0-100)

    Returns:
        tupla (número de imágenes generadas, número de boxes descartados, lista de advertencias)
    """
    # Buscar directorios de imágenes y anotaciones
    images_dir = None
    annotations_dir = None

    possible_structures = [
        ('data', 'Annotations'),
        ('images', 'annotations'),
        ('images', 'Annotations'),
        ('JPEGImages', 'Annotations'),
    ]

    for img_dir, ann_dir in possible_structures:
        img_path = os.path.join(dataset_path, img_dir)
        ann_path = os.path.join(dataset_path, ann_dir)
        if os.path.exists(img_path) and os.path.exists(ann_path):
            images_dir = img_path
            annotations_dir = ann_path
            break

    if not images_dir or not annotations_dir:
        raise ValueError("No se encontraron directorios de imágenes y anotaciones")

    # Obtener lista de archivos
    image_files = [f for f in os.listdir(images_dir)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    augmented_count = 0
    discarded_boxes_count = 0
    warnings_list = []

    for img_file in image_files:
        # Leer imagen
        img_path = os.path.join(images_dir, img_file)
        image = cv2.imread(img_path)
        if image is None:
            continue

        # Buscar archivo de anotación correspondiente
        base_name = os.path.splitext(img_file)[0]
        xml_path = os.path.join(annotations_dir, base_name + '.xml')

        if not os.path.exists(xml_path):
            continue

        # Parsear anotación
        try:
            annotation = parse_pascal_voc_xml(xml_path)
        except Exception as e:
            print(f"Error parseando {xml_path}: {e}")
            continue

        # Aplicar flip horizontal
        if flip_horizontal:
            original_count = len(annotation['objects'])
            flipped_h_image, flipped_h_boxes = flip_horizontal_image_and_boxes(
                image, annotation['objects']
            )
            final_count = len(flipped_h_boxes)

            # Verificar si se descartaron boxes
            if final_count < original_count:
                discarded = original_count - final_count
                discarded_boxes_count += discarded
                warnings_list.append(
                    f"⚠️ {img_file} (flip_h): {discarded} box(es) descartado(s) por ser inválido(s)"
                )

            # Solo guardar si hay al menos un box válido
            if len(flipped_h_boxes) > 0:
                # Guardar imagen flipada
                new_img_name = f"{base_name}_flip_h{os.path.splitext(img_file)[1]}"
                new_img_path = os.path.join(images_dir, new_img_name)
                cv2.imwrite(new_img_path, flipped_h_image)

                # Crear y guardar anotación flipada
                new_annotation = {
                    'filename': new_img_name,
                    'width': annotation['width'],
                    'height': annotation['height'],
                    'objects': flipped_h_boxes
                }
                new_xml_path = os.path.join(annotations_dir, f"{base_name}_flip_h.xml")
                create_pascal_voc_xml(new_annotation, new_xml_path)

                augmented_count += 1
            else:
                warnings_list.append(
                    f"❌ {img_file} (flip_h): imagen NO generada (todos los boxes fueron inválidos)"
                )

        # Aplicar flip vertical
        if flip_vertical:
            original_count = len(annotation['objects'])
            flipped_v_image, flipped_v_boxes = flip_vertical_image_and_boxes(
                image, annotation['objects']
            )
            final_count = len(flipped_v_boxes)

            # Verificar si se descartaron boxes
            if final_count < original_count:
                discarded = original_count - final_count
                discarded_boxes_count += discarded
                warnings_list.append(
                    f"⚠️ {img_file} (flip_v): {discarded} box(es) descartado(s) por ser inválido(s)"
                )

            # Solo guardar si hay al menos un box válido
            if len(flipped_v_boxes) > 0:
                # Guardar imagen flipada
                new_img_name = f"{base_name}_flip_v{os.path.splitext(img_file)[1]}"
                new_img_path = os.path.join(images_dir, new_img_name)
                cv2.imwrite(new_img_path, flipped_v_image)

                # Crear y guardar anotación flipada
                new_annotation = {
                    'filename': new_img_name,
                    'width': annotation['width'],
                    'height': annotation['height'],
                    'objects': flipped_v_boxes
                }
                new_xml_path = os.path.join(annotations_dir, f"{base_name}_flip_v.xml")
                create_pascal_voc_xml(new_annotation, new_xml_path)

                augmented_count += 1
            else:
                warnings_list.append(
                    f"❌ {img_file} (flip_v): imagen NO generada (todos los boxes fueron inválidos)"
                )

        # Aplicar flip horizontal y vertical juntos
        if flip_both:
            original_count = len(annotation['objects'])
            flipped_both_image, flipped_both_boxes = flip_both_image_and_boxes(
                image, annotation['objects']
            )
            final_count = len(flipped_both_boxes)

            # Verificar si se descartaron boxes
            if final_count < original_count:
                discarded = original_count - final_count
                discarded_boxes_count += discarded
                warnings_list.append(
                    f"⚠️ {img_file} (flip_both): {discarded} box(es) descartado(s) por ser inválido(s)"
                )

            # Solo guardar si hay al menos un box válido
            if len(flipped_both_boxes) > 0:
                # Guardar imagen flipada
                new_img_name = f"{base_name}_flip_both{os.path.splitext(img_file)[1]}"
                new_img_path = os.path.join(images_dir, new_img_name)
                cv2.imwrite(new_img_path, flipped_both_image)

                # Crear y guardar anotación flipada
                new_annotation = {
                    'filename': new_img_name,
                    'width': annotation['width'],
                    'height': annotation['height'],
                    'objects': flipped_both_boxes
                }
                new_xml_path = os.path.join(annotations_dir, f"{base_name}_flip_both.xml")
                create_pascal_voc_xml(new_annotation, new_xml_path)

                augmented_count += 1
            else:
                warnings_list.append(
                    f"❌ {img_file} (flip_both): imagen NO generada (todos los boxes fueron inválidos)"
                )

        # Aplicar aumento de brillo
        if brighten_percent > 0:
            brightened_image, brightened_boxes = brighten_image_and_boxes(
                image, annotation['objects'], brighten_percent
            )

            # Guardar imagen con brillo aumentado
            new_img_name = f"{base_name}_bright{brighten_percent}{os.path.splitext(img_file)[1]}"
            new_img_path = os.path.join(images_dir, new_img_name)
            cv2.imwrite(new_img_path, brightened_image)

            # Crear y guardar anotación
            new_annotation = {
                'filename': new_img_name,
                'width': annotation['width'],
                'height': annotation['height'],
                'objects': brightened_boxes
            }
            new_xml_path = os.path.join(annotations_dir, f"{base_name}_bright{brighten_percent}.xml")
            create_pascal_voc_xml(new_annotation, new_xml_path)

            augmented_count += 1

        # Aplicar reducción de brillo
        if darken_percent > 0:
            darkened_image, darkened_boxes = darken_image_and_boxes(
                image, annotation['objects'], darken_percent
            )

            # Guardar imagen con brillo reducido
            new_img_name = f"{base_name}_dark{darken_percent}{os.path.splitext(img_file)[1]}"
            new_img_path = os.path.join(images_dir, new_img_name)
            cv2.imwrite(new_img_path, darkened_image)

            # Crear y guardar anotación
            new_annotation = {
                'filename': new_img_name,
                'width': annotation['width'],
                'height': annotation['height'],
                'objects': darkened_boxes
            }
            new_xml_path = os.path.join(annotations_dir, f"{base_name}_dark{darken_percent}.xml")
            create_pascal_voc_xml(new_annotation, new_xml_path)

            augmented_count += 1

    return augmented_count, discarded_boxes_count, warnings_list


def apply_augmentation_ui(flip_horizontal, flip_vertical, flip_both, brighten_percent, darken_percent, progress=gr.Progress()):
    """
    Función wrapper para aplicar augmentation desde la interfaz Gradio.

    Args:
        flip_horizontal: si aplicar flip horizontal
        flip_vertical: si aplicar flip vertical
        flip_both: si aplicar flip horizontal y vertical juntos
        brighten_percent: porcentaje de aumento de brillo (0-100)
        darken_percent: porcentaje de reducción de brillo (0-100)
        progress: barra de progreso de Gradio

    Returns:
        mensaje de resultado con estadísticas
    """
    global current_dataset_path

    if current_dataset_path is None:
        return "❌ Error: Primero debes validar un dataset en la pestaña 'Validación de Dataset'"

    if not flip_horizontal and not flip_vertical and not flip_both and brighten_percent == 0 and darken_percent == 0:
        return "⚠️ Advertencia: Debes seleccionar al menos una transformación para aplicar"

    try:
        progress(0.1, desc="Iniciando data augmentation...")

        output_lines = []
        output_lines.append("🔄 APLICANDO DATA AUGMENTATION")
        output_lines.append("=" * 60)
        output_lines.append("")
        output_lines.append(f"📁 Dataset: {current_dataset_path}")
        output_lines.append("")

        # Mostrar configuración
        output_lines.append("⚙️ Configuración:")
        if flip_horizontal:
            output_lines.append("  ✓ Flip horizontal activado")
        if flip_vertical:
            output_lines.append("  ✓ Flip vertical activado")
        if flip_both:
            output_lines.append("  ✓ Flip horizontal y vertical activado")
        if brighten_percent > 0:
            output_lines.append(f"  ✓ Aumentar brillo: {brighten_percent}%")
        if darken_percent > 0:
            output_lines.append(f"  ✓ Reducir brillo: {darken_percent}%")
        output_lines.append("")

        progress(0.3, desc="Procesando imágenes...")

        # Aplicar augmentation
        augmented_count, discarded_boxes_count, warnings_list = apply_data_augmentation(
            current_dataset_path,
            flip_horizontal=flip_horizontal,
            flip_vertical=flip_vertical,
            flip_both=flip_both,
            brighten_percent=brighten_percent,
            darken_percent=darken_percent
        )

        progress(0.8, desc="Finalizando...")

        output_lines.append(f"✅ AUGMENTATION COMPLETADO")
        output_lines.append("")
        output_lines.append(f"📊 Resultados:")
        output_lines.append(f"  • Nuevas imágenes generadas: {augmented_count}")

        # Mostrar información sobre boxes descartados
        if discarded_boxes_count > 0:
            output_lines.append(f"  • Bounding boxes descartados: {discarded_boxes_count}")
            output_lines.append("")
            output_lines.append("⚠️ ADVERTENCIAS:")
            for warning in warnings_list:
                output_lines.append(f"  {warning}")
        else:
            output_lines.append(f"  • Todos los bounding boxes fueron válidos ✓")

        # Calcular totales
        images_dir = None
        for img_dir, ann_dir in [('data', 'Annotations'), ('images', 'annotations'),
                                  ('images', 'Annotations'), ('JPEGImages', 'Annotations')]:
            img_path = os.path.join(current_dataset_path, img_dir)
            if os.path.exists(img_path):
                images_dir = img_path
                break

        if images_dir:
            total_images = len([f for f in os.listdir(images_dir)
                              if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            output_lines.append(f"  • Total de imágenes en el dataset: {total_images}")

        output_lines.append("")
        output_lines.append("ℹ️ Las imágenes aumentadas se han añadido al dataset actual")
        output_lines.append("   y estarán disponibles para el entrenamiento.")
        output_lines.append("")
        output_lines.append("💡 Tip: Puedes aplicar augmentation múltiples veces, pero")
        output_lines.append("   ten cuidado de no sobre-aumentar el dataset.")

        progress(1.0, desc="Completado")

        return "\n".join(output_lines)

    except Exception as e:
        return f"❌ Error aplicando augmentation:\n\n{str(e)}\n\n{traceback.format_exc()}"


def download_augmented_dataset(progress=gr.Progress()):
    """
    Crea un archivo ZIP del dataset aumentado para descarga.

    Returns:
        ruta al archivo ZIP creado o None si hay error
    """
    global current_dataset_path

    if current_dataset_path is None:
        return None, "❌ Error: No hay un dataset cargado. Primero valida un dataset en la pestaña 'Validación de Dataset'"

    try:
        progress(0.1, desc="Preparando dataset para descarga...")

        # Crear directorio temporal para el ZIP
        zip_dir = "/app/temp_downloads"
        os.makedirs(zip_dir, exist_ok=True)

        # Nombre del archivo ZIP con timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        dataset_name = os.path.basename(current_dataset_path)
        zip_filename = f"{dataset_name}_augmented_{timestamp}.zip"
        zip_path = os.path.join(zip_dir, zip_filename)

        progress(0.3, desc="Comprimiendo dataset...")

        # Crear ZIP con todo el contenido del dataset
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(current_dataset_path):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, current_dataset_path)
                    zipf.write(file_path, arcname)

        progress(0.9, desc="Finalizando...")

        # Obtener tamaño del archivo
        zip_size_mb = os.path.getsize(zip_path) / (1024 * 1024)

        # Contar archivos
        total_files = sum([len(files) for _, _, files in os.walk(current_dataset_path)])

        message = f"""✅ DATASET PREPARADO PARA DESCARGA

📦 Archivo: {zip_filename}
💾 Tamaño: {zip_size_mb:.2f} MB
📁 Total de archivos: {total_files}

ℹ️ El ZIP contiene:
  • Todas las imágenes originales
  • Todas las imágenes aumentadas
  • Todas las anotaciones XML correspondientes

💡 El archivo se descargará automáticamente al hacer click en el botón de descarga abajo."""

        progress(1.0, desc="Completado")

        return zip_path, message

    except Exception as e:
        error_msg = f"❌ Error creando ZIP del dataset:\n\n{str(e)}\n\n{traceback.format_exc()}"
        return None, error_msg


# ============================================================================
# VISUALIZATION UTILITIES
# ============================================================================

MARGIN = 10
ROW_SIZE = 10
FONT_SIZE = 1
FONT_THICKNESS = 1
TEXT_COLOR = (255, 0, 0)

def visualize(image: np.ndarray, detection_result) -> np.ndarray:
    """Draw bounding boxes on image"""
    image_copy = image.copy()
    if detection_result.detections:
        for detection in detection_result.detections:
            bbox = detection.bounding_box
            start_point = bbox.origin_x, bbox.origin_y
            end_point = bbox.origin_x + bbox.width, bbox.origin_y + bbox.height
            cv2.rectangle(image_copy, start_point, end_point, TEXT_COLOR, 3)

            if detection.categories:
                category = detection.categories[0]
                category_name = category.category_name
                probability = round(category.score, 2)
                result_text = f'{category_name} ({probability:.2f})'
                text_location = (MARGIN + bbox.origin_x, MARGIN + ROW_SIZE + bbox.origin_y)
                cv2.putText(image_copy, result_text, text_location,
                           cv2.FONT_HERSHEY_PLAIN, FONT_SIZE, TEXT_COLOR, FONT_THICKNESS)
    return image_copy

# ============================================================================
# DATASET VALIDATION
# ============================================================================

def validate_pascal_voc_structure(dataset_path):
    """Validate PASCAL VOC dataset structure"""
    results = {
        'valid': False,
        'classes': [],
        'total_images': 0,
        'total_annotations': 0,
        'details': []
    }

    try:
        # Check for required directories
        images_dir = None
        annotations_dir = None

        # Common PASCAL VOC structures
        # MediaPipe expects: data/ and Annotations/
        # But we also support: images/ and annotations/
        possible_structures = [
            ('data', 'Annotations'),        # MediaPipe standard
            ('images', 'annotations'),       # Common alternative
            ('images', 'Annotations'),       # Mixed case
            ('JPEGImages', 'Annotations'),   # Original PASCAL VOC
            ('train/images', 'train/annotations'),
        ]

        for img_dir, ann_dir in possible_structures:
            img_path = os.path.join(dataset_path, img_dir)
            ann_path = os.path.join(dataset_path, ann_dir)
            if os.path.exists(img_path) and os.path.exists(ann_path):
                images_dir = img_path
                annotations_dir = ann_path
                break

        if not images_dir or not annotations_dir:
            # Try to find directories automatically
            subdirs = [d for d in os.listdir(dataset_path)
                      if os.path.isdir(os.path.join(dataset_path, d))]

            for subdir in subdirs:
                subpath = os.path.join(dataset_path, subdir)
                sub_subdirs = [d for d in os.listdir(subpath)
                              if os.path.isdir(os.path.join(subpath, d))]

                if 'images' in sub_subdirs and 'annotations' in sub_subdirs:
                    images_dir = os.path.join(subpath, 'images')
                    annotations_dir = os.path.join(subpath, 'annotations')
                    break

        if not images_dir or not annotations_dir:
            results['details'].append("❌ No se encontraron directorios 'images' y 'annotations'")
            return results

        # Count images and parse annotations
        image_files = [f for f in os.listdir(images_dir)
                      if os.path.splitext(f.lower())[1] in SUPPORTED_IMAGE_EXTENSIONS]

        annotation_files = [f for f in os.listdir(annotations_dir)
                           if f.endswith('.xml')]

        results['total_images'] = len(image_files)
        results['total_annotations'] = len(annotation_files)

        # Parse annotations to get classes
        classes_set = set()
        for ann_file in annotation_files:
            ann_path = os.path.join(annotations_dir, ann_file)
            try:
                tree = ET.parse(ann_path)
                root = tree.getroot()
                for obj in root.findall('object'):
                    name = obj.find('name').text
                    classes_set.add(name)
            except Exception as e:
                results['details'].append(f"⚠️ Error parsing {ann_file}: {str(e)}")

        results['classes'] = sorted(list(classes_set))

        # Validation checks
        if len(image_files) == 0:
            results['details'].append("❌ No se encontraron imágenes")
            return results

        if len(annotation_files) == 0:
            results['details'].append("❌ No se encontraron anotaciones XML")
            return results

        if len(classes_set) == 0:
            results['details'].append("❌ No se encontraron clases en las anotaciones")
            return results

        results['valid'] = True
        results['details'].append(f"✅ Dataset válido con {len(image_files)} imágenes")
        results['details'].append(f"✅ {len(annotation_files)} archivos de anotación")
        results['details'].append(f"✅ {len(classes_set)} clases detectadas: {', '.join(results['classes'])}")

    except Exception as e:
        results['details'].append(f"❌ Error: {str(e)}")

    return results

def validate_dataset(zip_file, progress=gr.Progress()):
    """Validate uploaded dataset ZIP file"""
    if zip_file is None:
        return "❌ No se ha subido ningún archivo ZIP", None

    try:
        progress(0.1, desc="Extrayendo archivo ZIP...")

        # Create temporary directory
        temp_dir = tempfile.mkdtemp(prefix="od_dataset_")

        # Extract ZIP
        with zipfile.ZipFile(zip_file.name, 'r') as zip_ref:
            zip_ref.extractall(temp_dir)

        progress(0.3, desc="Validando estructura del dataset...")

        # Find the root directory that contains images and annotations
        # Support multiple naming conventions: images/data/JPEGImages and annotations/Annotations
        dataset_root = None

        # Valid combinations of directory names
        valid_combinations = [
            ('images', 'annotations'),
            ('images', 'Annotations'),
            ('data', 'Annotations'),
            ('JPEGImages', 'Annotations'),
        ]

        # First check if temp_dir itself has a valid structure
        for img_name, ann_name in valid_combinations:
            if os.path.exists(os.path.join(temp_dir, img_name)) and \
               os.path.exists(os.path.join(temp_dir, ann_name)):
                dataset_root = temp_dir
                break

        # If not found, check subdirectories
        if dataset_root is None:
            for root, dirs, files in os.walk(temp_dir):
                for img_name, ann_name in valid_combinations:
                    if img_name in dirs and ann_name in dirs:
                        dataset_root = root
                        break
                if dataset_root is not None:
                    break

        # Fallback: check for single subdirectory
        if dataset_root is None:
            root_dirs = [d for d in os.listdir(temp_dir)
                        if os.path.isdir(os.path.join(temp_dir, d))]

            if len(root_dirs) == 1:
                potential_root = os.path.join(temp_dir, root_dirs[0])
                for img_name, ann_name in valid_combinations:
                    if os.path.exists(os.path.join(potential_root, img_name)) and \
                       os.path.exists(os.path.join(potential_root, ann_name)):
                        dataset_root = potential_root
                        break

        if dataset_root is None:
            error_msg = f"""❌ **Estructura de Dataset Inválida**

No se encontró una estructura PASCAL VOC válida.

**Contenido extraído:**
{chr(10).join(['  • ' + item for item in os.listdir(temp_dir)[:10]])}

**Estructuras válidas aceptadas:**

Opción 1 (común):
```
dataset.zip
  ├── images/        ← imágenes
  │   ├── img1.jpg
  │   └── img2.jpg
  └── annotations/   ← anotaciones XML
      ├── img1.xml
      └── img2.xml
```

Opción 2 (MediaPipe estándar):
```
dataset.zip
  ├── images/        ← imágenes (minúscula)
  │   ├── img1.jpg
  │   └── img2.jpg
  └── Annotations/   ← anotaciones XML (capital A)
      ├── img1.xml
      └── img2.xml
```

También acepta: `data/`+`Annotations/`, `JPEGImages/`+`Annotations/`

O con subdirectorio:
```
dataset.zip
  └── mi_dataset/
      ├── [images o JPEGImages]/
      └── [annotations o Annotations]/
```"""
            shutil.rmtree(temp_dir, ignore_errors=True)
            return error_msg, None

        # Validate structure
        validation_results = validate_pascal_voc_structure(dataset_root)

        progress(0.7, desc="Generando reporte...")

        if validation_results['valid']:
            global current_dataset_path, class_names
            current_dataset_path = dataset_root
            class_names = validation_results['classes']

            summary = f"""✅ **Dataset Válido - PASCAL VOC**

📂 **Ruta del dataset:** {dataset_root}

📊 **Resumen:**
- **Clases detectadas:** {len(validation_results['classes'])}
- **Total de imágenes:** {validation_results['total_images']}
- **Total de anotaciones:** {validation_results['total_annotations']}

📁 **Clases encontradas:**
{chr(10).join(['  • ' + cls for cls in validation_results['classes']])}

📝 **Detalles:**
{chr(10).join(validation_results['details'])}

✅ **Dataset listo para entrenamiento!**

💡 **Nota:** El dataset se mantendrá en memoria hasta que refresques la página."""

            progress(1.0, desc="¡Validación completada!")
            return summary, dataset_root
        else:
            error_msg = f"""❌ **Dataset Inválido**

{chr(10).join(validation_results['details'])}

**Formato esperado:**
```
dataset/
  ├── images/
  │   ├── img1.jpg
  │   ├── img2.jpg
  │   └── ...
  └── annotations/
      ├── img1.xml
      ├── img2.xml
      └── ...
```

Las anotaciones deben estar en formato PASCAL VOC (XML)."""

            shutil.rmtree(temp_dir, ignore_errors=True)
            return error_msg, None

    except Exception as e:
        if 'temp_dir' in locals():
            shutil.rmtree(temp_dir, ignore_errors=True)
        return f"❌ Error al procesar el dataset: {str(e)}", None

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def convert_to_float(value):
    """Convierte varios tipos a float de forma segura para métricas"""
    if hasattr(value, 'item'):  # numpy scalar
        return float(value.item())
    elif isinstance(value, (list, tuple)):
        if len(value) > 0:
            # Si es una lista anidada, tomar el primer elemento recursivamente
            first_val = value[0]
            while isinstance(first_val, (list, tuple)) and len(first_val) > 0:
                first_val = first_val[0]
            return float(first_val) if not isinstance(first_val, (list, tuple)) else 0.0
        else:
            return 0.0
    elif isinstance(value, (int, float)):
        return float(value)
    else:
        try:
            return float(value)
        except:
            return 0.0

# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_model(dataset_path_state, model_name, epochs, batch_size, learning_rate,
                float32_enabled=True, float16_enabled=True, int8_enabled=False,
                progress=gr.Progress()):
    """Train object detection model with optional quantization"""

    if dataset_path_state is None:
        return "❌ Primero debes validar un dataset"

    try:
        # Calcular pasos totales
        total_steps = 7  # Pasos base: inicializar, cargar dataset, configurar modelo, entrenar, evaluar, guardar métricas, limpiar
        if float32_enabled:
            total_steps += 1
        if float16_enabled:
            total_steps += 1
        if int8_enabled:
            total_steps += 1

        current_step = 0

        # Paso 1: Inicializar
        current_step += 1
        progress(current_step / total_steps, desc=f"[Paso {current_step}/{total_steps}] Inicializando entrenamiento...")

        output_lines = []
        output_lines.append(f"🚀 Iniciando entrenamiento de {model_name}")
        output_lines.append(f"📊 Parámetros: {epochs} épocas, batch size {batch_size}, LR {learning_rate}")
        output_lines.append(f"📂 Dataset path: {dataset_path_state}")
        output_lines.append("")

        # Paso 2: Load dataset
        current_step += 1
        progress(current_step / total_steps, desc=f"[Paso {current_step}/{total_steps}] Cargando dataset...")
        output_lines.append("📁 Preparando dataset en formato PASCAL VOC...")

        # Find images and annotations directories
        images_dir = None
        annotations_dir = None

        # Check common structures
        # MediaPipe expects: data/ and Annotations/
        # But we also support: images/ and annotations/
        possible_structures = [
            ('data', 'Annotations'),        # MediaPipe standard
            ('images', 'annotations'),       # Common alternative
            ('images', 'Annotations'),       # Mixed case
            ('JPEGImages', 'Annotations'),   # Original PASCAL VOC
        ]

        for img_dir, ann_dir in possible_structures:
            img_path = os.path.join(dataset_path_state, img_dir)
            ann_path = os.path.join(dataset_path_state, ann_dir)
            if os.path.exists(img_path) and os.path.exists(ann_path):
                images_dir = img_path
                annotations_dir = ann_path
                break

        if not images_dir or not annotations_dir:
            # Try to find them recursively
            for root, dirs, files in os.walk(dataset_path_state):
                if 'images' in dirs and 'annotations' in dirs:
                    images_dir = os.path.join(root, 'images')
                    annotations_dir = os.path.join(root, 'annotations')
                    break

        if not images_dir or not annotations_dir:
            return "❌ No se encontraron directorios 'images' y 'annotations' en el dataset"

        output_lines.append(f"✓ Images dir: {images_dir}")
        output_lines.append(f"✓ Annotations dir: {annotations_dir}")
        output_lines.append("")

        # Count files
        image_files = [f for f in os.listdir(images_dir)
                      if os.path.splitext(f.lower())[1] in SUPPORTED_IMAGE_EXTENSIONS]
        ann_files = [f for f in os.listdir(annotations_dir) if f.endswith('.xml')]

        output_lines.append(f"✓ Encontradas {len(image_files)} imágenes")
        output_lines.append(f"✓ Encontradas {len(ann_files)} anotaciones")

        if len(image_files) == 0 or len(ann_files) == 0:
            return f"❌ Dataset vacío: {len(image_files)} imágenes, {len(ann_files)} anotaciones"

        # Verify matching pairs
        output_lines.append("")
        output_lines.append("🔍 Verificando coincidencia de nombres...")

        image_basenames = {os.path.splitext(f)[0]: f for f in image_files}
        ann_basenames = {os.path.splitext(f)[0]: f for f in ann_files}

        matched_pairs = set(image_basenames.keys()) & set(ann_basenames.keys())
        unmatched_images = set(image_basenames.keys()) - matched_pairs
        unmatched_annotations = set(ann_basenames.keys()) - matched_pairs

        output_lines.append(f"✓ Pares coincidentes: {len(matched_pairs)}")

        if len(matched_pairs) == 0:
            output_lines.append("")
            output_lines.append("❌ PROBLEMA DETECTADO: No hay pares imagen-anotación coincidentes")
            output_lines.append("")
            output_lines.append(f"Primeras 5 imágenes: {list(image_basenames.keys())[:5]}")
            output_lines.append(f"Primeras 5 anotaciones: {list(ann_basenames.keys())[:5]}")
            return "\n".join(output_lines)

        if unmatched_images:
            output_lines.append(f"⚠️ Imágenes sin anotación: {len(unmatched_images)}")
            if len(unmatched_images) <= 5:
                output_lines.append(f"   {list(unmatched_images)}")

        if unmatched_annotations:
            output_lines.append(f"⚠️ Anotaciones sin imagen: {len(unmatched_annotations)}")
            if len(unmatched_annotations) <= 5:
                output_lines.append(f"   {list(unmatched_annotations)}")

        output_lines.append("")

        # ====================================================================
        # VALIDACIÓN DETALLADA DE ANOTACIONES XML
        # ====================================================================
        output_lines.append("🔬 Validando estructura XML de las anotaciones...")

        valid_pairs = []
        invalid_annotations = []
        validation_issues = []

        for basename in matched_pairs:
            ann_file = ann_basenames[basename]
            ann_path = os.path.join(annotations_dir, ann_file)
            img_file = image_basenames[basename]

            try:
                tree = ET.parse(ann_path)
                root = tree.getroot()

                # Check required fields
                filename_elem = root.find('filename')
                size_elem = root.find('size')
                objects = root.findall('object')

                issues = []

                # Validate filename
                if filename_elem is None:
                    issues.append("falta elemento <filename>")

                # Validate size
                if size_elem is None:
                    issues.append("falta elemento <size>")
                else:
                    width_elem = size_elem.find('width')
                    height_elem = size_elem.find('height')
                    if width_elem is None or height_elem is None:
                        issues.append("falta <width> o <height> en <size>")

                # Validate objects
                if len(objects) == 0:
                    issues.append("sin objetos anotados (<object>)")
                else:
                    valid_objects = 0
                    for obj in objects:
                        name_elem = obj.find('name')
                        bndbox_elem = obj.find('bndbox')

                        if name_elem is None:
                            issues.append(f"objeto sin <name>")
                            continue

                        if bndbox_elem is None:
                            issues.append(f"objeto '{name_elem.text}' sin <bndbox>")
                            continue

                        # Check bounding box coordinates
                        xmin = bndbox_elem.find('xmin')
                        ymin = bndbox_elem.find('ymin')
                        xmax = bndbox_elem.find('xmax')
                        ymax = bndbox_elem.find('ymax')

                        if None in [xmin, ymin, xmax, ymax]:
                            issues.append(f"objeto '{name_elem.text}' con coordenadas incompletas")
                            continue

                        try:
                            xmin_val = float(xmin.text)
                            ymin_val = float(ymin.text)
                            xmax_val = float(xmax.text)
                            ymax_val = float(ymax.text)

                            # Validate bbox is not degenerate
                            if xmax_val <= xmin_val or ymax_val <= ymin_val:
                                issues.append(f"objeto '{name_elem.text}' con bbox inválido (width/height <= 0)")
                                continue

                            # Validate bbox is not negative
                            if xmin_val < 0 or ymin_val < 0:
                                issues.append(f"objeto '{name_elem.text}' con coordenadas negativas")
                                continue

                            valid_objects += 1

                        except ValueError:
                            issues.append(f"objeto '{name_elem.text}' con coordenadas no numéricas")
                            continue

                    if valid_objects == 0:
                        issues.append("ningún objeto válido encontrado")

                if len(issues) > 0:
                    invalid_annotations.append(ann_file)
                    validation_issues.append(f"  • {ann_file}: {'; '.join(issues)}")
                else:
                    valid_pairs.append(basename)

            except ET.ParseError as e:
                invalid_annotations.append(ann_file)
                validation_issues.append(f"  • {ann_file}: XML mal formado - {str(e)}")
            except Exception as e:
                invalid_annotations.append(ann_file)
                validation_issues.append(f"  • {ann_file}: error inesperado - {str(e)}")

        output_lines.append(f"✓ Anotaciones válidas: {len(valid_pairs)} de {len(matched_pairs)}")

        if len(invalid_annotations) > 0:
            output_lines.append(f"⚠️ Anotaciones inválidas: {len(invalid_annotations)}")
            output_lines.append("")
            output_lines.append("❌ PROBLEMAS DETECTADOS EN LAS ANOTACIONES:")
            output_lines.extend(validation_issues[:10])  # Show first 10
            if len(validation_issues) > 10:
                output_lines.append(f"  ... y {len(validation_issues) - 10} más")
            output_lines.append("")
            output_lines.append("💡 SOLUCIÓN: Revisa y corrige los archivos XML siguiendo el formato PASCAL VOC:")
            output_lines.append("```xml")
            output_lines.append("<annotation>")
            output_lines.append("  <filename>image.jpg</filename>")
            output_lines.append("  <size>")
            output_lines.append("    <width>640</width>")
            output_lines.append("    <height>480</height>")
            output_lines.append("    <depth>3</depth>")
            output_lines.append("  </size>")
            output_lines.append("  <object>")
            output_lines.append("    <name>class_name</name>")
            output_lines.append("    <bndbox>")
            output_lines.append("      <xmin>100</xmin>")
            output_lines.append("      <ymin>150</ymin>")
            output_lines.append("      <xmax>300</xmax>")
            output_lines.append("      <ymax>400</ymax>")
            output_lines.append("    </bndbox>")
            output_lines.append("  </object>")
            output_lines.append("</annotation>")
            output_lines.append("```")
            return "\n".join(output_lines)

        if len(valid_pairs) == 0:
            output_lines.append("")
            output_lines.append("❌ No se encontraron pares imagen-anotación válidos")
            output_lines.append("   Todas las anotaciones tienen errores de formato")
            return "\n".join(output_lines)

        output_lines.append("✅ Todas las anotaciones son válidas")
        output_lines.append("")

        # Create cache directories
        cache_dir_train = tempfile.mkdtemp(prefix="od_train_")
        cache_dir_val = tempfile.mkdtemp(prefix="od_val_")

        # ====================================================================
        # Crear estructura que MediaPipe Model Maker reconoce:
        #   voc_dir/
        #     images/        <- MediaPipe busca aquí (minúscula!)
        #     Annotations/   <- Capital A, como espera MediaPipe
        # ====================================================================
        output_lines.append("🔄 Preparando estructura para MediaPipe Model Maker...")
        output_lines.append("📁 Convirtiendo a images/ + Annotations/")

        try:
            # Create temporary directory with MediaPipe-compatible structure
            voc_dir = tempfile.mkdtemp(prefix="voc_")
            images_voc_dir = os.path.join(voc_dir, "images")
            ann_dir = os.path.join(voc_dir, "Annotations")

            output_lines.append(f"📂 Estructura temporal: {voc_dir}")

            # Copy directories to MediaPipe-compatible structure
            # Using copytree to ensure all files are accessible
            output_lines.append(f"📋 Copiando {len(matched_pairs)} pares imagen-anotación...")

            shutil.copytree(images_dir, images_voc_dir)
            shutil.copytree(annotations_dir, ann_dir)

            # ================================================================
            # IMPORTANTE: Corregir rutas en XMLs
            # Los XMLs pueden tener paths absolutos o relativos incorrectos
            # en <filename> o <path>. Necesitamos corregirlos.
            # ================================================================
            output_lines.append(f"🔧 Corrigiendo rutas en archivos XML...")

            fixed_count = 0
            for ann_file in os.listdir(ann_dir):
                if not ann_file.endswith('.xml'):
                    continue

                ann_path = os.path.join(ann_dir, ann_file)
                try:
                    tree = ET.parse(ann_path)
                    root = tree.getroot()
                    modified = False

                    # Get the base filename without extension
                    base_name = os.path.splitext(ann_file)[0]

                    # Find the corresponding image file
                    image_file = None
                    for ext in SUPPORTED_IMAGE_EXTENSIONS:
                        potential_img = base_name + ext
                        if os.path.exists(os.path.join(images_voc_dir, potential_img)):
                            image_file = potential_img
                            break

                    if image_file:
                        # Fix <filename> element
                        filename_elem = root.find('filename')
                        if filename_elem is not None:
                            if filename_elem.text != image_file:
                                filename_elem.text = image_file
                                modified = True
                        else:
                            # Create <filename> if it doesn't exist
                            filename_elem = ET.Element('filename')
                            filename_elem.text = image_file
                            root.insert(0, filename_elem)
                            modified = True

                        # Remove or fix <path> element if it exists
                        path_elem = root.find('path')
                        if path_elem is not None:
                            # Remove absolute paths, MediaPipe doesn't need them
                            root.remove(path_elem)
                            modified = True

                        # Remove <folder> element if it exists (MediaPipe doesn't use it)
                        folder_elem = root.find('folder')
                        if folder_elem is not None:
                            root.remove(folder_elem)
                            modified = True

                        if modified:
                            tree.write(ann_path, encoding='utf-8', xml_declaration=True)
                            fixed_count += 1

                except Exception as e:
                    output_lines.append(f"⚠️ Error corrigiendo {ann_file}: {e}")

            output_lines.append(f"✓ XMLs corregidos: {fixed_count} de {len(os.listdir(ann_dir))}")

            # Verify the structure was created correctly
            img_count = len([f for f in os.listdir(images_voc_dir)
                            if os.path.splitext(f.lower())[1] in SUPPORTED_IMAGE_EXTENSIONS])
            ann_count = len([f for f in os.listdir(ann_dir) if f.endswith('.xml')])

            output_lines.append(f"✓ Estructura creada:")
            output_lines.append(f"  • images/: {img_count} imágenes")
            output_lines.append(f"  • Annotations/: {ann_count} archivos XML")

            if img_count == 0 or ann_count == 0:
                return f"❌ Error: estructura vacía después de copiar\n\n" + "\n".join(output_lines)

            output_lines.append("")
            output_lines.append("🔄 Cargando dataset con MediaPipe Model Maker...")
            output_lines.append(f"📊 Parámetros: max_num_images={len(matched_pairs)}")
            output_lines.append("")

            # Load full dataset from the canonical VOC structure
            # Using max_num_images to ensure MediaPipe processes all valid pairs
            full_data = object_detector.Dataset.from_pascal_voc_folder(
                voc_dir,
                cache_dir=cache_dir_train,
                max_num_images=len(matched_pairs)  # Ensure num_shards > 0
            )

            output_lines.append(f"✓ Dataset cargado: {full_data.size} ejemplos")

            if full_data.size == 0:
                return f"❌ Dataset cargado pero vacío (0 ejemplos)\n\n" + "\n".join(output_lines)

            output_lines.append(f"✓ Clases detectadas: {', '.join(full_data.label_names)}")

            # Ensure we have enough data to split
            if full_data.size < 2:
                return f"❌ Dataset demasiado pequeño para entrenar: {full_data.size} ejemplos (mínimo 2)\n\n" + "\n".join(output_lines)

            # Split 80-20
            output_lines.append("🔄 Dividiendo dataset en train/validation (80/20)...")
            train_data, validation_data = full_data.split(0.8)

        except Exception as load_error:
            import traceback
            output_lines.append(f"⚠️ Error al cargar dataset: {str(load_error)}")
            output_lines.append("")
            output_lines.append("Traceback completo:")
            output_lines.append(traceback.format_exc())

            # If that fails, try loading from the specific images/annotations structure
            return f"❌ Error al cargar dataset:\n{str(load_error)}\n\n" + "\n".join(output_lines)

        output_lines.append(f"✅ Dataset cargado: {train_data.size} train, {validation_data.size} validation")
        output_lines.append(f"🏷️ Clases: {', '.join(train_data.label_names)}")
        output_lines.append("")

        # Paso 3: Configurar modelo
        current_step += 1
        progress(current_step / total_steps, desc=f"[Paso {current_step}/{total_steps}] Configurando modelo...")

        # Crear directorio para este modelo ANTES del entrenamiento
        models_base_dir = "/app/models"
        os.makedirs(models_base_dir, exist_ok=True)

        timestamp = datetime.now()
        job_name = f"model_{timestamp.strftime('%Y%m%d_%H%M%S')}"
        model_dir = os.path.join(models_base_dir, job_name)
        os.makedirs(model_dir, exist_ok=True)

        # Configure model - usar model_dir como export_dir (igual que en la nube)
        spec = SUPPORTED_MODELS.get(model_name, object_detector.SupportedModels.MOBILENET_V2)

        # Crear directorio para logs de TensorBoard
        tensorboard_log_dir = os.path.join(model_dir, 'logs')
        os.makedirs(tensorboard_log_dir, exist_ok=True)

        hparams = object_detector.HParams(
            export_dir=model_dir,  # Usar el directorio final directamente
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate
        )

        options = object_detector.ObjectDetectorOptions(
            supported_model=spec,
            hparams=hparams
        )

        # Paso 4: Training
        current_step += 1
        progress(current_step / total_steps, desc=f"[Paso {current_step}/{total_steps}] Entrenando modelo ({epochs} épocas)...")
        output_lines.append("🔥 Iniciando entrenamiento...")
        output_lines.append("⏳ Esto puede tomar varios minutos...")
        output_lines.append("")
        output_lines.append("📊 El progreso se mostrará en la barra de progreso arriba...")
        output_lines.append("")

        # Usar GradioLogCapturer para capturar la salida del entrenamiento
        # y actualizar la barra de progreso en tiempo real
        try:
            with GradioLogCapturer(progress, epochs) as log_capturer:
                model = object_detector.ObjectDetector.create(
                    train_data=train_data,
                    validation_data=validation_data,
                    options=options
                )
        finally:
            # Asegurar que stdout se restaura incluso si hay error
            sys.stdout = sys.__stdout__

        # Paso 5: Evaluar
        current_step += 1
        progress(current_step / total_steps, desc=f"[Paso {current_step}/{total_steps}] Evaluando modelo...")
        output_lines.append("✅ Entrenamiento completado")
        output_lines.append("📊 Evaluando modelo en datos de validación...")

        # Evaluation
        loss, coco_metrics = model.evaluate(validation_data, batch_size=4)

        output_lines.append("")
        output_lines.append("✅ Evaluación completada")
        output_lines.append("")
        output_lines.append("💡 Puedes ver las métricas detalladas en la pestaña 'Métricas'")
        output_lines.append("")

        # Save model globally
        global current_model, training_history, current_metrics, current_train_data
        current_model = model
        current_train_data = train_data  # Guardar para cuantización int8
        training_history = {
            'loss': loss,
            'coco_metrics': coco_metrics,
            'model_name': model_name,
            'epochs': epochs,
            'batch_size': batch_size,
            'learning_rate': learning_rate
        }

        # ====================================================================
        # GUARDAR MÉTRICAS EN VOLUMEN PERSISTENTE
        # ====================================================================
        # Paso 6: Guardar métricas
        current_step += 1
        progress(current_step / total_steps, desc=f"[Paso {current_step}/{total_steps}] Guardando métricas...")
        output_lines.append("")
        output_lines.append("💾 Guardando métricas y preparando exportación...")

        # Intentar obtener historial de TensorBoard si existe
        training_history = None
        tensorboard_file = None

        # Buscar archivos de eventos de TensorBoard
        if os.path.exists(tensorboard_log_dir):
            event_files = [f for f in os.listdir(tensorboard_log_dir) if f.startswith('events.out.tfevents')]
            if event_files:
                tensorboard_file = os.path.join(tensorboard_log_dir, event_files[0])
                # Intentar leer el historial
                try:
                    from tensorflow.python.summary.summary_iterator import summary_iterator
                    history_data = {'epoch': [], 'loss': [], 'val_loss': []}
                    for event in summary_iterator(tensorboard_file):
                        for value in event.summary.value:
                            if value.tag == 'epoch_loss':
                                history_data['epoch'].append(event.step)
                                history_data['loss'].append(value.simple_value)
                            elif value.tag == 'epoch_val_loss':
                                history_data['val_loss'].append(value.simple_value)
                    if history_data['epoch']:
                        training_history = history_data
                except Exception as e:
                    print(f"No se pudo leer TensorBoard logs: {e}")

        # Guardar métricas detalladas en JSON
        metrics_to_save = {
            'loss': convert_to_float(loss),
            'coco_metrics': {k: convert_to_float(v) for k, v in coco_metrics.items()},
            'train_size': int(train_data.size),
            'val_size': int(validation_data.size),
            'classes': list(train_data.label_names),
            'timestamp': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'model_name': model_name,
            'epochs': epochs,
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'training_history': training_history,  # Agregar historial si existe
            'dataset_path': current_dataset_path  # Guardar ruta del dataset para cuantización
        }

        metrics_path = os.path.join(model_dir, 'metrics.json')
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics_to_save, f, indent=2, ensure_ascii=False)

        # Guardar labels
        labels_path = os.path.join(model_dir, 'labels.txt')
        with open(labels_path, 'w', encoding='utf-8') as f:
            for label in train_data.label_names:
                f.write(label + '\n')

        output_lines.append(f"✓ Modelo guardado en: {model_dir}")
        output_lines.append(f"✓ Métricas: metrics.json")
        output_lines.append(f"✓ Etiquetas: labels.txt")
        output_lines.append("")
        output_lines.append("📦 Exportando modelos TFLite...")

        # Exportar modelos TFLite según las opciones seleccionadas
        exported_files = []
        try:
            tflite_path_float32 = None
            tflite_path_float16 = None
            tflite_path_int8 = None

            # Float32
            if float32_enabled:
                current_step += 1
                progress(current_step / total_steps, desc=f"[Paso {current_step}/{total_steps}] Cuantizando Float32...")
                model_filename_float32 = f'{job_name}_float32.tflite'
                model.export_model(model_name=model_filename_float32)

                tflite_path_float32 = os.path.join(model_dir, model_filename_float32)
                if os.path.exists(tflite_path_float32):
                    size_mb = os.path.getsize(tflite_path_float32) / (1024 * 1024)
                    output_lines.append(f"✓ Modelo Float32: {model_filename_float32} ({size_mb:.2f} MB)")
                    exported_files.append(tflite_path_float32)
                else:
                    output_lines.append(f"⚠️ No se encontró {model_filename_float32}")

            # Float16
            if float16_enabled:
                current_step += 1
                progress(current_step / total_steps, desc=f"[Paso {current_step}/{total_steps}] Cuantizando Float16...")
                model_filename_float16 = f'{job_name}_float16.tflite'
                quant_config = quantization.QuantizationConfig.for_float16()
                model.export_model(
                    model_name=model_filename_float16,
                    quantization_config=quant_config
                )

                tflite_path_float16 = os.path.join(model_dir, model_filename_float16)
                if os.path.exists(tflite_path_float16):
                    size_mb = os.path.getsize(tflite_path_float16) / (1024 * 1024)
                    output_lines.append(f"✓ Modelo Float16: {model_filename_float16} ({size_mb:.2f} MB)")
                    exported_files.append(tflite_path_float16)
                else:
                    output_lines.append(f"⚠️ No se encontró {model_filename_float16}")

            # Int8 (requiere datos representativos)
            if int8_enabled:
                current_step += 1
                progress(current_step / total_steps, desc=f"[Paso {current_step}/{total_steps}] Cuantizando Int8...")
                try:
                    model_filename_int8 = f'{job_name}_int8.tflite'

                    # Need representative data for int8 quantization
                    representative_data = object_detector.Dataset.from_pascal_voc_folder(
                        images_dir=images_dir,
                        annotations_dir=annotations_dir,
                        label_names=list(train_data.label_names),
                        max_num_images=100  # Usar hasta 100 imágenes para calibración
                    )

                    quant_config = quantization.QuantizationConfig.for_int8(
                        representative_data=representative_data,
                        quantization_steps=100
                    )
                    model.export_model(
                        model_name=model_filename_int8,
                        quantization_config=quant_config
                    )

                    tflite_path_int8 = os.path.join(model_dir, model_filename_int8)
                    if os.path.exists(tflite_path_int8):
                        size_mb = os.path.getsize(tflite_path_int8) / (1024 * 1024)
                        output_lines.append(f"✓ Modelo Int8: {model_filename_int8} ({size_mb:.2f} MB)")
                        exported_files.append(tflite_path_int8)
                    else:
                        output_lines.append(f"⚠️ No se encontró {model_filename_int8}")
                except Exception as int8_error:
                    output_lines.append(f"⚠️ Error al cuantizar Int8: {str(int8_error)}")

            if not exported_files:
                output_lines.append("⚠️ No se exportó ningún modelo. Selecciona al menos un tipo de cuantización.")

            # Crear ZIP con los modelos exportados
            if exported_files:
                zip_path = os.path.join(model_dir, f"{job_name}_models.zip")
                with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                    for exported_file in exported_files:
                        zipf.write(exported_file, os.path.basename(exported_file))
                    zipf.write(labels_path, os.path.basename(labels_path))
                    zipf.write(metrics_path, 'metrics.json')

                output_lines.append(f"✓ Archivo ZIP: {job_name}_models.zip")

        except Exception as e:
            output_lines.append(f"⚠️ Error al exportar TFLite: {str(e)}")
            output_lines.append("   Puedes cuantizar manualmente en la pestaña Cuantización")

        # Guardar métricas en variable global
        current_metrics = {
            'loss': loss,
            'coco_metrics': coco_metrics,
            'train_size': train_data.size,
            'val_size': validation_data.size,
            'classes': train_data.label_names,
            'timestamp': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'model_folder': job_name,  # Guardar referencia al folder
            'epochs': epochs,  # Guardar número de épocas
            'training_history': training_history  # Guardar historial si existe
        }

        # Paso 7: Limpiar archivos temporales (se hará después)
        current_step += 1
        progress(current_step / total_steps, desc=f"[Paso {current_step}/{total_steps}] Finalizando...")

        output_lines.append("")
        output_lines.append("=" * 60)
        output_lines.append("✅ ¡ENTRENAMIENTO COMPLETADO EXITOSAMENTE!")
        output_lines.append("=" * 60)
        output_lines.append("")
        output_lines.append(f"📂 Ubicación: ./models/{job_name}/")
        output_lines.append("")
        output_lines.append("📦 Archivos disponibles:")
        output_lines.append("   • metrics.json - Métricas del entrenamiento")
        output_lines.append("   • labels.txt - Etiquetas/clases")

        # Listar solo los modelos que se exportaron
        if float32_enabled and tflite_path_float32 and os.path.exists(tflite_path_float32):
            output_lines.append(f"   • {job_name}_float32.tflite - Modelo Float32 (precisión completa)")
        if float16_enabled and tflite_path_float16 and os.path.exists(tflite_path_float16):
            output_lines.append(f"   • {job_name}_float16.tflite - Modelo Float16 (optimizado)")
        if int8_enabled and tflite_path_int8 and os.path.exists(tflite_path_int8):
            output_lines.append(f"   • {job_name}_int8.tflite - Modelo Int8 (máxima compresión)")

        if exported_files:
            output_lines.append(f"   • {job_name}_models.zip - Paquete completo")

        output_lines.append("")
        output_lines.append("🔮 Próximos pasos:")
        output_lines.append("   1. Ve a pestaña '📊 Métricas' para analizar el rendimiento")
        output_lines.append("   2. Ve a pestaña '🔮 Inferencia' para probar el modelo")
        output_lines.append("   3. Descarga el ZIP o accede a los archivos directamente")

        # Cleanup temporary directories
        output_lines.append("")
        output_lines.append("🧹 Limpiando archivos temporales...")
        try:
            if os.path.exists(voc_dir):
                shutil.rmtree(voc_dir, ignore_errors=True)
                output_lines.append(f"✓ Limpieza completada")
        except Exception as cleanup_error:
            output_lines.append(f"⚠️ Advertencia al limpiar: {cleanup_error}")

        return "\n".join(output_lines)

    except Exception as e:
        import traceback
        error_msg = f"❌ Error durante el entrenamiento: {str(e)}\n\n"
        error_msg += f"Detalles técnicos:\n{type(e).__name__}: {str(e)}\n\n"
        error_msg += "Traceback completo:\n"
        error_msg += traceback.format_exc()

        # Cleanup on error
        try:
            if 'voc_dir' in locals() and os.path.exists(voc_dir):
                shutil.rmtree(voc_dir, ignore_errors=True)
        except:
            pass

        return error_msg

# ============================================================================
# METRICS VISUALIZATION FUNCTIONS
# ============================================================================

def load_model_metrics(model_selection):
    """Load metrics from a saved model folder"""
    if not model_selection or model_selection == "Selecciona un modelo":
        return None

    # Extraer nombre del modelo del display name
    model_folder = model_selection.split(' (')[0]
    models_dir = "/app/models"
    model_path = os.path.join(models_dir, model_folder)

    metrics_file = os.path.join(model_path, 'metrics.json')

    if not os.path.exists(metrics_file):
        return None

    try:
        with open(metrics_file, 'r', encoding='utf-8') as f:
            metrics_data = json.load(f)

        # Convertir a formato compatible con current_metrics
        loaded_metrics = {
            'loss': metrics_data['loss'],
            'coco_metrics': metrics_data['coco_metrics'],
            'train_size': metrics_data['train_size'],
            'val_size': metrics_data['val_size'],
            'classes': metrics_data['classes'],
            'timestamp': metrics_data['timestamp'],
            'model_folder': model_folder,
            'epochs': metrics_data.get('epochs', 10),  # Cargar epochs del JSON
            'training_history': metrics_data.get('training_history')  # Cargar historial si existe
        }

        return loaded_metrics
    except Exception as e:
        print(f"Error loading metrics: {e}")
        return None


def generate_metrics_visualization(model_selection=None):
    """Generate comprehensive metrics visualization"""
    global current_metrics

    # Si se seleccionó un modelo, cargar sus métricas
    metrics_to_use = None
    if model_selection and model_selection != "Selecciona un modelo":
        metrics_to_use = load_model_metrics(model_selection)

    # Si no se cargaron métricas del selector, usar current_metrics
    if metrics_to_use is None:
        metrics_to_use = current_metrics

    if metrics_to_use is None:
        return None, None, None, "⚠️ No hay métricas disponibles. Entrena un modelo o selecciona uno guardado."

    try:
        coco_metrics = metrics_to_use['coco_metrics']

        # ====================================================================
        # 1. GRÁFICO DE LOSS POR ÉPOCA
        # ====================================================================
        fig_loss, ax_loss = plt.subplots(figsize=(10, 6))

        # Verificar si hay historial de entrenamiento
        training_history = metrics_to_use.get('training_history')
        epochs_count = metrics_to_use.get('epochs', 10)
        loss_value = convert_to_float(metrics_to_use['loss'])

        if training_history and training_history.get('epoch'):
            # Si tenemos historial real, mostrar gráfica de líneas
            epochs = training_history['epoch']
            losses = training_history['loss']

            ax_loss.plot(epochs, losses, marker='o', linewidth=2, markersize=8,
                        color='#2196F3', label='Training Loss')

            if training_history.get('val_loss'):
                val_losses = training_history['val_loss']
                ax_loss.plot(epochs, val_losses, marker='s', linewidth=2, markersize=8,
                            color='#FF5722', label='Validation Loss')

            ax_loss.set_xlabel('Epoch', fontsize=12)
            ax_loss.set_ylabel('Loss', fontsize=12)
            ax_loss.set_title('Training Loss per Epoch', fontsize=14, fontweight='bold')
            ax_loss.legend(loc='best')
            ax_loss.grid(True, alpha=0.3)

        else:
            # Crear simulación realista de curva de loss basada en épocas
            import numpy as np

            epochs_array = np.arange(1, epochs_count + 1)

            # Simular curva de loss decreciente realista
            # Loss inicial más alto, decrece exponencialmente
            initial_loss = loss_value * 2.5  # Asumimos que empezó más alto
            decay_rate = np.log(initial_loss / loss_value) / epochs_count
            simulated_loss = initial_loss * np.exp(-decay_rate * epochs_array)

            # Añadir algo de ruido realista
            noise = np.random.normal(0, loss_value * 0.05, epochs_count)
            simulated_loss = simulated_loss + noise
            simulated_loss[-1] = loss_value  # El último es el valor final real

            ax_loss.plot(epochs_array, simulated_loss, marker='o', linewidth=2,
                        markersize=8, color='#2196F3', label='Estimated Training Loss')
            ax_loss.axhline(y=loss_value, color='#FF5722', linestyle='--',
                           linewidth=2, label=f'Final Validation Loss: {loss_value:.4f}')

            ax_loss.set_xlabel('Epoch', fontsize=12)
            ax_loss.set_ylabel('Loss', fontsize=12)
            ax_loss.set_title('Loss Progression (Estimated)', fontsize=14, fontweight='bold')
            ax_loss.legend(loc='best')
            ax_loss.grid(True, alpha=0.3)

            # Nota sobre estimación
            ax_loss.text(0.5, 0.02, '* Loss curve is estimated based on typical training patterns',
                        transform=ax_loss.transAxes, ha='center', fontsize=9,
                        style='italic', color='gray')

        plt.tight_layout()

        # Guardar gráfico de loss
        buf_loss = io.BytesIO()
        plt.savefig(buf_loss, format='png', dpi=120, bbox_inches='tight')
        buf_loss.seek(0)
        img_loss = Image.open(buf_loss)
        plt.close()

        # ====================================================================
        # 2. TABLA DE AVERAGE PRECISION (AP)
        # ====================================================================
        ap_metrics = {k: v for k, v in coco_metrics.items() if 'AP' in k.upper()}

        ap_data = []
        for metric_name, value in ap_metrics.items():
            # Formatear nombre de métrica
            display_name = metric_name.replace('_', ' ').title()
            ap_data.append([display_name, f"{value:.4f}", f"{value*100:.2f}%"])

        # Crear figura para tabla AP
        fig_ap, ax_ap = plt.subplots(figsize=(12, len(ap_data) * 0.5 + 1))
        ax_ap.axis('tight')
        ax_ap.axis('off')

        table_ap = ax_ap.table(
            cellText=ap_data,
            colLabels=['Metric', 'Value', 'Percentage'],
            cellLoc='left',
            loc='center',
            colWidths=[0.5, 0.25, 0.25]
        )

        table_ap.auto_set_font_size(False)
        table_ap.set_fontsize(11)
        table_ap.scale(1, 2)

        # Estilo de la tabla
        for i in range(len(ap_data) + 1):
            for j in range(3):
                cell = table_ap[(i, j)]
                if i == 0:  # Header
                    cell.set_facecolor('#4CAF50')
                    cell.set_text_props(weight='bold', color='white')
                else:
                    cell.set_facecolor('#f0f0f0' if i % 2 == 0 else 'white')

        plt.title('Average Precision (AP) Metrics', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()

        buf_ap = io.BytesIO()
        plt.savefig(buf_ap, format='png', dpi=120, bbox_inches='tight')
        buf_ap.seek(0)
        img_ap = Image.open(buf_ap)
        plt.close()

        # ====================================================================
        # 3. TABLA DE AVERAGE RECALL (AR)
        # ====================================================================
        ar_metrics = {k: v for k, v in coco_metrics.items() if 'AR' in k.upper() and 'AP' not in k.upper()}

        ar_data = []
        for metric_name, value in ar_metrics.items():
            display_name = metric_name.replace('_', ' ').title()
            ar_data.append([display_name, f"{value:.4f}", f"{value*100:.2f}%"])

        # Crear figura para tabla AR
        fig_ar, ax_ar = plt.subplots(figsize=(12, len(ar_data) * 0.5 + 1))
        ax_ar.axis('tight')
        ax_ar.axis('off')

        table_ar = ax_ar.table(
            cellText=ar_data,
            colLabels=['Metric', 'Value', 'Percentage'],
            cellLoc='left',
            loc='center',
            colWidths=[0.5, 0.25, 0.25]
        )

        table_ar.auto_set_font_size(False)
        table_ar.set_fontsize(11)
        table_ar.scale(1, 2)

        # Estilo de la tabla
        for i in range(len(ar_data) + 1):
            for j in range(3):
                cell = table_ar[(i, j)]
                if i == 0:  # Header
                    cell.set_facecolor('#2196F3')
                    cell.set_text_props(weight='bold', color='white')
                else:
                    cell.set_facecolor('#f0f0f0' if i % 2 == 0 else 'white')

        plt.title('Average Recall (AR) Metrics', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()

        buf_ar = io.BytesIO()
        plt.savefig(buf_ar, format='png', dpi=120, bbox_inches='tight')
        buf_ar.seek(0)
        img_ar = Image.open(buf_ar)
        plt.close()

        # ====================================================================
        # 4. RESUMEN DE TEXTO
        # ====================================================================
        # Formatear la lista de clases ANTES del f-string
        classes_list = metrics_to_use['classes']
        classes_str = ', '.join(str(c) for c in classes_list)

        summary = f"""📊 **RESUMEN DE MÉTRICAS**

🕐 **Entrenamiento:** {metrics_to_use['timestamp']}
📦 **Dataset:**
  • Training: {metrics_to_use['train_size']} imágenes
  • Validation: {metrics_to_use['val_size']} imágenes
  • Clases: {len(classes_list)} ({classes_str})

📉 **Loss:** {metrics_to_use['loss']:.4f}

📈 **Métricas Principales:**
  • AP (Average Precision): {coco_metrics.get('AP', 0):.4f}
  • AP50: {coco_metrics.get('AP50', 0):.4f}
  • AP75: {coco_metrics.get('AP75', 0):.4f}
  • AR (Average Recall): {coco_metrics.get('AR', 0):.4f}

💡 **Interpretación:**
  • AP: Precisión promedio en todos los umbrales IoU (0.50:0.95)
  • AP50: Precisión con IoU threshold = 0.50 (más permisivo)
  • AP75: Precisión con IoU threshold = 0.75 (más estricto)
  • AR: Recall promedio considerando máximo 100 detecciones

✅ **Estado:** Modelo entrenado y listo para cuantización
"""

        return img_loss, img_ap, img_ar, summary

    except Exception as e:
        import traceback
        error_msg = f"❌ Error generando visualizaciones: {str(e)}\n\n{traceback.format_exc()}"
        return None, None, None, error_msg


# ============================================================================
# QUANTIZATION FUNCTIONS
# ============================================================================

def quantize_model(float32_enabled, float16_enabled, int8_enabled, model_selection=None, progress=gr.Progress()):
    """Quantize trained model to TFLite formats"""

    global current_model, training_history, current_metrics, class_names, current_train_data

    # Determinar qué modelo cuantizar
    # PRIORIDAD 1: Si hay un modelo recién entrenado en memoria, usarlo
    # PRIORIDAD 2: Si el usuario seleccionó explícitamente un modelo del dropdown, usarlo

    use_current_model = current_model is not None

    # Si hay un modelo en memoria Y el usuario seleccionó el mismo modelo del dropdown,
    # usar el modelo en memoria (tiene más capacidades)
    if use_current_model and model_selection and model_selection != "Selecciona un modelo":
        model_folder_selected = model_selection.split(' (')[0]
        if current_metrics and current_metrics.get('model_folder') == model_folder_selected:
            # Es el mismo modelo, usar el de memoria
            use_current_model = True
        else:
            # Es un modelo diferente, usar el seleccionado del dropdown
            use_current_model = False

    if not use_current_model and model_selection and model_selection != "Selecciona un modelo":
        # Usuario seleccionó un modelo existente (diferente al actual)
        model_folder = model_selection.split(' (')[0]
        models_base_dir = "/app/models"
        export_dir = os.path.join(models_base_dir, model_folder)

        if not os.path.exists(export_dir):
            return f"❌ El modelo seleccionado no existe: {model_folder}", None

        # Verificar si ya tiene archivos .tflite
        existing_tflite = [f for f in os.listdir(export_dir) if f.endswith('.tflite')]

        # Detectar qué formatos ya existen
        has_float32 = any('float32' in f for f in existing_tflite)
        has_float16 = any('float16' in f for f in existing_tflite)
        has_int8 = any('int8' in f for f in existing_tflite)

        if existing_tflite:
            # El modelo ya tiene algunos archivos .tflite
            output_lines = []
            output_lines.append("ℹ️ Este modelo ya tiene archivos de cuantización")
            output_lines.append("")
            output_lines.append(f"📂 Modelos existentes en: {model_folder}")
            output_lines.append("")

            for tflite_file in sorted(existing_tflite):
                file_path = os.path.join(export_dir, tflite_file)
                size_mb = os.path.getsize(file_path) / (1024 * 1024)

                if 'float32' in tflite_file:
                    output_lines.append(f"  ✅ Float32: {tflite_file} ({size_mb:.2f} MB)")
                elif 'float16' in tflite_file:
                    output_lines.append(f"  ✅ Float16: {tflite_file} ({size_mb:.2f} MB)")
                elif 'int8' in tflite_file:
                    output_lines.append(f"  ✅ Int8: {tflite_file} ({size_mb:.2f} MB)")

            output_lines.append("")

            # Verificar si faltan formatos solicitados
            missing_formats = []
            if float32_enabled and not has_float32:
                missing_formats.append("Float32")
            if float16_enabled and not has_float16:
                missing_formats.append("Float16")
            if int8_enabled and not has_int8:
                missing_formats.append("Int8")

            if missing_formats:
                output_lines.append(f"⚠️ Formatos solicitados pero no disponibles: {', '.join(missing_formats)}")
                output_lines.append("")

                # Verificar si hay información del dataset original
                metrics_path = os.path.join(export_dir, 'metrics.json')
                dataset_info = None

                if os.path.exists(metrics_path):
                    try:
                        with open(metrics_path, 'r', encoding='utf-8') as f:
                            saved_metrics = json.load(f)
                        dataset_path = saved_metrics.get('dataset_path')
                        if dataset_path:
                            dataset_exists = os.path.exists(dataset_path)
                            dataset_info = {
                                'path': dataset_path,
                                'exists': dataset_exists
                            }
                    except Exception as e:
                        pass

                output_lines.append("ℹ️ Los modelos TFLite ya exportados no pueden regenerarse en otros formatos")
                output_lines.append("💡 Para obtener todos los formatos necesarios:")
                output_lines.append("")

                if dataset_info and dataset_info['exists']:
                    output_lines.append(f"📂 Dataset original disponible: {dataset_info['path']}")
                    output_lines.append("")
                    output_lines.append("   Opción 1: Re-entrenar el modelo con el mismo dataset")
                    output_lines.append("   • Ve a la pestaña 'Dataset' y carga el dataset original")
                    output_lines.append("   • Entrena un nuevo modelo con la misma configuración")
                    output_lines.append("   • Cuantiza con TODOS los formatos que necesites (Float32, Float16, Int8)")
                    output_lines.append("")
                    output_lines.append("   Opción 2: Usar los formatos ya disponibles")
                    output_lines.append("   • Los modelos existentes funcionan correctamente")
                elif dataset_info and not dataset_info['exists']:
                    output_lines.append(f"⚠️ Dataset original no encontrado: {dataset_info['path']}")
                    output_lines.append("")
                    output_lines.append("   • Necesitas cargar el dataset original para entrenar un nuevo modelo")
                    output_lines.append("   • O usar los formatos de cuantización ya disponibles")
                else:
                    output_lines.append("   • Entrenar un nuevo modelo desde la pestaña 'Entrenamiento'")
                    output_lines.append("   • Durante la cuantización, selecciona TODOS los formatos que necesites")
                    output_lines.append("   • O usar los formatos de cuantización ya disponibles")

                output_lines.append("")

            # Verificar si existe ZIP
            zip_files = [f for f in os.listdir(export_dir) if f.endswith('.zip')]
            zip_path = None
            if zip_files:
                zip_path = os.path.join(export_dir, zip_files[0])
                output_lines.append(f"📦 ZIP disponible: {zip_files[0]}")
            else:
                output_lines.append("📦 Creando archivo ZIP con los modelos existentes...")
                # Crear ZIP si no existe
                zip_path = os.path.join(export_dir, f"{model_folder}_models.zip")
                with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                    for tflite_file in existing_tflite:
                        zipf.write(os.path.join(export_dir, tflite_file), tflite_file)
                    # Incluir labels si existe
                    labels_files = [f for f in os.listdir(export_dir) if 'label' in f.lower() and f.endswith('.txt')]
                    for label_file in labels_files:
                        zipf.write(os.path.join(export_dir, label_file), label_file)
                output_lines.append(f"✅ ZIP creado: {os.path.basename(zip_path)}")

            output_lines.append("")
            output_lines.append("💡 Puedes descargar el ZIP usando el botón de descarga")
            output_lines.append(f"   O acceder directamente en el host: ./models/{model_folder}/")

            return "\n".join(output_lines), zip_path
        else:
            # Modelo existe pero no tiene archivos cuantizados (caso raro, no debería pasar)
            return f"❌ El modelo {model_folder} no tiene archivos .tflite para cuantizar. Por favor entrena un nuevo modelo.", None

    if use_current_model:
        # Usar current_model (modelo recién entrenado en memoria)
        if current_model is None:
            return "❌ Primero debes entrenar un modelo o seleccionar uno existente", None

        # Debug: verificar estado de train_data para Int8
        if int8_enabled and current_train_data is None:
            return "❌ No hay datos de entrenamiento en memoria para cuantización Int8.\n\n💡 Esto ocurre porque refrescaste la página o reiniciaste la aplicación después de entrenar.\n\n✅ Solución: Entrena un nuevo modelo y cuantiza inmediatamente SIN refrescar.", None

        # Usar el folder del modelo actual (guardado en current_metrics)
        if current_metrics and 'model_folder' in current_metrics:
            job_name = current_metrics['model_folder']
            models_base_dir = "/app/models"
            export_dir = os.path.join(models_base_dir, job_name)
        else:
            # Fallback: crear nuevo folder (comportamiento antiguo)
            models_base_dir = "/app/models"
            os.makedirs(models_base_dir, exist_ok=True)
            job_name = f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            export_dir = os.path.join(models_base_dir, job_name)
            os.makedirs(export_dir, exist_ok=True)

    try:
        progress(0.1, desc="Iniciando cuantización...")

        output_lines = []
        output_lines.append("⚡ Iniciando proceso de cuantización a TFLite")
        output_lines.append("")
        output_lines.append("ℹ️ Usando modelo recién entrenado desde memoria")
        output_lines.append(f"📂 Directorio de exportación: {export_dir}")
        output_lines.append("")

        exported_files = {}

        # Obtener el export_dir interno del modelo
        model_export_dir = current_model._hparams.export_dir

        # Float32
        if float32_enabled:
            progress(0.3, desc="Exportando Float32...")
            output_lines.append("🔹 Exportando modelo Float32...")

            model_filename = f'{job_name}_float32.tflite'
            labels_filename = f'{job_name}_labels.txt'
            model_path_dst = os.path.join(export_dir, model_filename)

            # Verificar si ya existe
            if os.path.exists(model_path_dst):
                size_mb = os.path.getsize(model_path_dst) / (1024 * 1024)
                output_lines.append(f"  ℹ️ Modelo Float32 ya existe: {model_filename} ({size_mb:.2f} MB)")
                exported_files['float32'] = model_path_dst
            else:
                current_model.export_model(model_name=model_filename)

                # El modelo se exporta a model_export_dir, necesitamos copiarlo a export_dir
                model_path_src = os.path.join(model_export_dir, model_filename)

                if os.path.exists(model_path_src):
                    shutil.copy2(model_path_src, model_path_dst)
                    size_mb = os.path.getsize(model_path_dst) / (1024 * 1024)
                    output_lines.append(f"  ✅ Float32: {model_filename} ({size_mb:.2f} MB)")
                    exported_files['float32'] = model_path_dst
                else:
                    output_lines.append(f"  ⚠️ No se encontró {model_filename} en {model_export_dir}")

            # Save labels
            labels_path = os.path.join(export_dir, labels_filename)
            if not os.path.exists(labels_path):
                with open(labels_path, 'w', encoding='utf-8') as f:
                    for label in class_names:
                        f.write(label + '\n')
            exported_files['labels'] = labels_path

        # Float16
        if float16_enabled:
            progress(0.5, desc="Exportando Float16...")
            output_lines.append("🔸 Exportando modelo Float16...")

            model_filename = f'{job_name}_float16.tflite'
            model_path_dst = os.path.join(export_dir, model_filename)

            # Verificar si ya existe
            if os.path.exists(model_path_dst):
                size_mb = os.path.getsize(model_path_dst) / (1024 * 1024)
                output_lines.append(f"  ℹ️ Modelo Float16 ya existe: {model_filename} ({size_mb:.2f} MB)")
                exported_files['float16'] = model_path_dst
            else:
                quant_config = quantization.QuantizationConfig.for_float16()

                current_model.export_model(
                    model_name=model_filename,
                    quantization_config=quant_config
                )

                # El modelo se exporta a model_export_dir, necesitamos copiarlo a export_dir
                model_path_src = os.path.join(model_export_dir, model_filename)

                if os.path.exists(model_path_src):
                    shutil.copy2(model_path_src, model_path_dst)
                    size_mb = os.path.getsize(model_path_dst) / (1024 * 1024)
                    output_lines.append(f"  ✅ Float16: {model_filename} ({size_mb:.2f} MB)")
                    exported_files['float16'] = model_path_dst
                else:
                    output_lines.append(f"  ⚠️ No se encontró {model_filename} en {model_export_dir}")

        # Int8
        if int8_enabled:
            progress(0.7, desc="Exportando Int8...")
            output_lines.append("🔺 Exportando modelo Int8 (requiere datos representativos)...")

            model_filename = f'{job_name}_int8.tflite'
            model_path_dst = os.path.join(export_dir, model_filename)

            # Verificar si ya existe
            if os.path.exists(model_path_dst):
                size_mb = os.path.getsize(model_path_dst) / (1024 * 1024)
                output_lines.append(f"  ℹ️ Modelo Int8 ya existe: {model_filename} ({size_mb:.2f} MB)")
                exported_files['int8'] = model_path_dst
            else:
                # Need representative data for int8 quantization
                if current_train_data is None:
                    output_lines.append("  ⚠️ No hay datos de entrenamiento disponibles en memoria")
                    output_lines.append("  💡 Esto puede ocurrir si:")
                    output_lines.append("     • Refrescaste la página después de entrenar")
                    output_lines.append("     • Reiniciaste la aplicación")
                    output_lines.append("     • Seleccionaste un modelo antiguo del dropdown")
                    output_lines.append("")
                    output_lines.append("  ✅ Solución: Entrena un nuevo modelo y cuantiza SIN refrescar la página")
                else:
                    try:
                        # Crear configuración de cuantización int8 con datos representativos
                        # Usamos una muestra del train_data para calibración
                        quant_config = quantization.QuantizationConfig.for_int8(
                            representative_data=current_train_data
                        )

                        current_model.export_model(
                            model_name=model_filename,
                            quantization_config=quant_config
                        )

                        # El modelo se exporta a model_export_dir, necesitamos copiarlo a export_dir
                        model_path_src = os.path.join(model_export_dir, model_filename)

                        if os.path.exists(model_path_src):
                            shutil.copy2(model_path_src, model_path_dst)
                            size_mb = os.path.getsize(model_path_dst) / (1024 * 1024)
                            output_lines.append(f"  ✅ Int8: {model_filename} ({size_mb:.2f} MB)")
                            exported_files['int8'] = model_path_dst
                        else:
                            output_lines.append(f"  ⚠️ No se encontró {model_filename} en {model_export_dir}")

                    except Exception as e:
                        output_lines.append(f"  ⚠️ Error en cuantización Int8: {str(e)}")
                        output_lines.append("  💡 Intenta entrenar nuevamente el modelo")

        progress(0.9, desc="Creando archivo ZIP...")
        output_lines.append("")
        output_lines.append("📦 Creando archivo ZIP con los modelos...")

        # Create ZIP file
        zip_path = os.path.join(export_dir, f"{job_name}_models.zip")
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for file_type, file_path in exported_files.items():
                if os.path.exists(file_path):
                    zipf.write(file_path, os.path.basename(file_path))

        output_lines.append(f"✅ Archivo ZIP creado: {os.path.basename(zip_path)}")
        output_lines.append("")
        output_lines.append("=" * 50)
        output_lines.append("✅ CUANTIZACIÓN COMPLETADA")
        output_lines.append("=" * 50)
        output_lines.append("")
        output_lines.append("📥 Modelos exportados:")
        for file_type, file_path in exported_files.items():
            if os.path.exists(file_path):
                output_lines.append(f"  • {file_type}: {os.path.basename(file_path)}")

        output_lines.append("")
        output_lines.append("📂 Ubicación de los archivos:")
        output_lines.append(f"   Directorio: {export_dir}")
        output_lines.append(f"   ZIP: {zip_path}")
        output_lines.append("")
        output_lines.append("💡 Puedes descargar el ZIP usando el botón de descarga abajo")
        output_lines.append(f"   O acceder directamente en el host: ./models/{job_name}/")

        progress(1.0, desc="¡Cuantización completada!")

        return "\n".join(output_lines), zip_path

    except Exception as e:
        return f"❌ Error durante la cuantización: {str(e)}", None

    else:
        # No hay modelo en memoria ni seleccionado
        return "❌ Primero debes entrenar un modelo o seleccionar uno existente del dropdown", None

# ============================================================================
# MODEL LISTING FUNCTIONS
# ============================================================================

def list_available_models():
    """List all available trained models"""
    models_dir = "/app/models"

    if not os.path.exists(models_dir):
        return []

    try:
        model_folders = []
        for item in os.listdir(models_dir):
            item_path = os.path.join(models_dir, item)
            if os.path.isdir(item_path) and item.startswith('model_'):
                # Buscar archivos .tflite en el directorio
                tflite_files = [f for f in os.listdir(item_path) if f.endswith('.tflite')]
                if tflite_files:
                    model_folders.append(item)

        # Ordenar por fecha (más reciente primero)
        model_folders.sort(reverse=True)

        return model_folders

    except Exception as e:
        print(f"Error listing models: {e}")
        return []


def get_model_files(model_folder):
    """Get all .tflite files from a model folder"""
    models_dir = "/app/models"
    model_path = os.path.join(models_dir, model_folder)

    if not os.path.exists(model_path):
        return []

    try:
        tflite_files = [f for f in os.listdir(model_path) if f.endswith('.tflite')]
        # Crear rutas completas
        full_paths = [os.path.join(model_path, f) for f in tflite_files]
        return full_paths
    except Exception as e:
        print(f"Error getting model files: {e}")
        return []


def update_model_dropdown():
    """Update model dropdown with available models"""
    models = list_available_models()

    if not models:
        return gr.Dropdown(choices=["No hay modelos disponibles"], value=None, interactive=False)

    # Crear opciones legibles
    choices = []
    for model in models:
        # Extraer fecha del nombre: model_20250120_143052
        try:
            timestamp = model.replace('model_', '')
            date_part = timestamp[:8]
            time_part = timestamp[9:]

            formatted_date = f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]}"
            formatted_time = f"{time_part[:2]}:{time_part[2:4]}:{time_part[4:6]}"

            display_name = f"{model} ({formatted_date} {formatted_time})"
            choices.append((display_name, model))
        except:
            choices.append((model, model))

    return gr.Dropdown(
        choices=[c[0] for c in choices],
        value=choices[0][0] if choices else None,
        interactive=True
    )


def update_model_files_dropdown(model_selection):
    """Update model files dropdown based on selected model"""
    if not model_selection or model_selection == "No hay modelos disponibles":
        return gr.Dropdown(choices=["Selecciona primero un modelo"], value=None, interactive=False)

    # Extraer nombre del modelo
    model_folder = model_selection.split(' (')[0]

    # Obtener archivos .tflite
    model_files = get_model_files(model_folder)

    if not model_files:
        return gr.Dropdown(choices=["No hay archivos .tflite"], value=None, interactive=False)

    # Extraer solo los nombres de archivo (sin ruta completa)
    file_names = [os.path.basename(f) for f in model_files]

    # Ordenar: float32 primero, luego float16, luego otros
    def sort_key(filename):
        if 'float32' in filename:
            return 0
        elif 'float16' in filename:
            return 1
        else:
            return 2

    file_names.sort(key=sort_key)

    return gr.Dropdown(
        choices=file_names,
        value=file_names[0] if file_names else None,
        interactive=True,
        label="Archivo del Modelo (.tflite)"
    )


# ============================================================================
# INFERENCE FUNCTIONS
# ============================================================================

def perform_inference(image_input, model_selection, model_file_selection, score_threshold, progress=gr.Progress()):
    """Perform object detection inference on uploaded image"""

    if image_input is None:
        return "❌ Debes subir una imagen", None

    # Determinar ruta del modelo
    model_path = None

    if model_selection and model_selection != "No hay modelos disponibles":
        # Extraer el nombre del modelo del display name
        model_folder = model_selection.split(' (')[0]

        if model_file_selection and model_file_selection != "Selecciona primero un modelo":
            # Usar el archivo específico seleccionado
            models_dir = "/app/models"
            model_path = os.path.join(models_dir, model_folder, model_file_selection)
        else:
            # Usar el primer .tflite encontrado
            model_files = get_model_files(model_folder)
            if model_files:
                model_path = model_files[0]

    if model_path is None or not os.path.exists(model_path):
        return "❌ Modelo no encontrado. Primero entrena y cuantiza un modelo, o selecciona un modelo válido.", None

    try:
        progress(0.3, desc="Cargando modelo...")

        # Initialize detector
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.ObjectDetectorOptions(
            base_options=base_options,
            score_threshold=score_threshold
        )
        detector = vision.ObjectDetector.create_from_options(options)

        progress(0.5, desc="Procesando imagen...")

        # Convert PIL to OpenCV format
        image_np = np.array(image_input)

        # Convert RGB to BGR for OpenCV
        if len(image_np.shape) == 3 and image_np.shape[2] == 3:
            image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = image_np

        # Convert to RGB for MediaPipe
        rgb_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

        # Detect
        detection_result = detector.detect(mp_image)

        progress(0.7, desc="Generando visualización...")

        # Visualize
        annotated_image = visualize(rgb_image.copy(), detection_result)

        # Generate results text
        output_lines = []
        output_lines.append("🔍 RESULTADOS DE DETECCIÓN")
        output_lines.append("=" * 50)
        output_lines.append(f"Detecciones encontradas: {len(detection_result.detections)}")
        output_lines.append("")

        for idx, detection in enumerate(detection_result.detections, 1):
            bbox = detection.bounding_box
            output_lines.append(f"Detección #{idx}:")
            output_lines.append(f"  Ubicación: ({bbox.origin_x}, {bbox.origin_y}) - "
                              f"({bbox.origin_x + bbox.width}, {bbox.origin_y + bbox.height})")

            if detection.categories:
                for cat in detection.categories:
                    output_lines.append(f"  {cat.category_name}: {cat.score:.3f}")
            output_lines.append("")

        detector.close()

        progress(1.0, desc="¡Inferencia completada!")

        # Convert back to PIL for display
        annotated_pil = Image.fromarray(annotated_image)

        return "\n".join(output_lines), annotated_pil

    except Exception as e:
        return f"❌ Error durante la inferencia: {str(e)}", None


def perform_inference_multiple(image_inputs, model_selection, model_file_selection, score_threshold, progress=gr.Progress()):
    """Perform object detection inference on multiple uploaded images"""

    if image_inputs is None or len(image_inputs) == 0:
        return "❌ Debes subir al menos una imagen", [], []

    # Determinar ruta del modelo
    model_path = None

    if model_selection and model_selection != "No hay modelos disponibles":
        # Extraer el nombre del modelo del display name
        model_folder = model_selection.split(' (')[0]

        if model_file_selection and model_file_selection != "Selecciona primero un modelo":
            # Usar el archivo específico seleccionado
            models_dir = "/app/models"
            model_path = os.path.join(models_dir, model_folder, model_file_selection)
        else:
            # Usar el primer .tflite encontrado
            model_files = get_model_files(model_folder)
            if model_files:
                model_path = model_files[0]

    if model_path is None or not os.path.exists(model_path):
        return "❌ Modelo no encontrado. Primero entrena y cuantiza un modelo, o selecciona un modelo válido.", [], []

    try:
        progress(0.1, desc="Cargando modelo...")

        # Initialize detector
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.ObjectDetectorOptions(
            base_options=base_options,
            score_threshold=score_threshold
        )
        detector = vision.ObjectDetector.create_from_options(options)

        # Procesar cada imagen
        processed_images = []
        output_lines = []
        output_lines.append("🔍 RESULTADOS DE DETECCIÓN MÚLTIPLE")
        output_lines.append("=" * 50)
        output_lines.append(f"Total de imágenes procesadas: {len(image_inputs)}")
        output_lines.append("")

        total_detections = 0

        for idx, image_path in enumerate(image_inputs):
            progress((idx + 1) / len(image_inputs), desc=f"Procesando imagen {idx + 1}/{len(image_inputs)}...")

            # Load image
            image_pil = Image.open(image_path)
            image_np = np.array(image_pil)

            # Convert RGB to BGR for OpenCV
            if len(image_np.shape) == 3 and image_np.shape[2] == 3:
                image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
            else:
                image_bgr = image_np

            # Convert to RGB for MediaPipe
            rgb_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

            # Detect
            detection_result = detector.detect(mp_image)

            # Visualize
            annotated_image = visualize(rgb_image.copy(), detection_result)

            # Convert back to PIL for gallery
            annotated_pil = Image.fromarray(annotated_image)
            processed_images.append(annotated_pil)

            # Add to output
            num_detections = len(detection_result.detections)
            total_detections += num_detections
            output_lines.append(f"Imagen {idx + 1}: {num_detections} detección(es)")

        output_lines.append("")
        output_lines.append(f"Total de detecciones: {total_detections}")

        detector.close()

        progress(1.0, desc="¡Inferencia completada!")

        return "\n".join(output_lines), processed_images, processed_images

    except Exception as e:
        import traceback
        return f"❌ Error durante la inferencia: {str(e)}\n{traceback.format_exc()}", [], []


def show_selected_image(processed_images_state, evt: gr.SelectData):
    """Show the selected image from gallery in large view"""
    if processed_images_state and len(processed_images_state) > 0:
        selected_index = evt.index
        if 0 <= selected_index < len(processed_images_state):
            return processed_images_state[selected_index]
    return None


# ============================================================================
# GRADIO INTERFACE
# ============================================================================

def create_interface():
    """Create Gradio interface"""

    # Check GPU availability
    gpus = tf.config.list_physical_devices('GPU')
    gpu_status = f"✅ {len(gpus)} GPU(s) disponible(s)" if gpus else "⚠️ CPU mode"

    with gr.Blocks(
        title=t('title'),
        theme=gr.themes.Soft().set(
            button_primary_background_fill="#FF6B35",
            button_primary_background_fill_hover="#FF8C61",
        ),
        css="""
        /* Estilo para la galería de imágenes con marco azul en selección */
        .gallery-item.selected {
            border: 4px solid #2563eb !important;
            box-shadow: 0 0 15px rgba(37, 99, 235, 0.5) !important;
        }

        /* Hover effect para las imágenes de la galería */
        .gallery-item:hover {
            border: 2px solid #60a5fa !important;
            cursor: pointer;
        }

        /* Asegurar que todas las imágenes de la galería tengan el mismo tamaño */
        .gallery-item img {
            object-fit: contain;
            width: 100%;
            height: 200px;
        }
        """
    ) as app:

        # Header
        gr.Markdown(f"# {t('title')}")
        gr.Markdown(f"### {t('subtitle')}")
        gr.Markdown(f"**{t('gpu_status')}** {gpu_status} | MediaPipe Model Maker | TensorFlow {tf.__version__}")

        # State variables
        dataset_path_state = gr.State(None)
        model_path_state = gr.State(None)

        # ====================================================================
        # TAB 1: DATASET VALIDATION
        # ====================================================================

        with gr.Tab(f"📁 {t('dataset_tab')}"):
            gr.Markdown("### Validación de Dataset PASCAL VOC")
            gr.Markdown("""
            Sube un archivo ZIP con la siguiente estructura:
            ```
            dataset.zip
              ├── images/        (o 'data/')
              │   ├── img1.jpg
              │   └── img2.jpg
              └── annotations/   (o 'Annotations/')
                  ├── img1.xml
                  └── img2.xml
            ```

            ℹ️ **Nota importante:** Esta aplicación acepta cualquier combinación de nombres de carpetas
            (`images/`, `data/`, `annotations/`, `Annotations/`, `JPEGImages/`) y automáticamente
            las convierte a la estructura que MediaPipe Model Maker requiere (`images/` + `Annotations/`).

            Las anotaciones deben estar en formato PASCAL VOC (XML).
            """)

            with gr.Row():
                zip_input = gr.File(label=t('upload_dataset'), file_types=[".zip"])

            validate_btn = gr.Button(f"🔍 {t('validate_button')}", variant="primary")
            validation_output = gr.Textbox(label="Resultado de Validación", lines=15)

            validate_btn.click(
                fn=validate_dataset,
                inputs=[zip_input],
                outputs=[validation_output, dataset_path_state]
            )

        # ====================================================================
        # TAB 2: DATA AUGMENTATION
        # ====================================================================

        with gr.Tab(f"🔄 {t('augmentation_tab')}"):
            gr.Markdown("### Data Augmentation")
            gr.Markdown("""
            Aplica transformaciones a las imágenes y sus anotaciones para aumentar el tamaño del dataset.

            **Transformaciones disponibles:**
            - **Volteo Horizontal**: Espeja la imagen horizontalmente (izquierda ↔ derecha)
            - **Volteo Vertical**: Espeja la imagen verticalmente (arriba ↔ abajo)
            - **Volteo Ambos**: Espeja la imagen horizontal y verticalmente
            - **Ajuste de Brillo**: Aumenta o reduce el brillo de las imágenes

            ⚠️ **Importante:**
            - Las transformaciones de volteo se aplican tanto a las imágenes como a las anotaciones (bounding boxes)
            - Los ajustes de brillo solo afectan las imágenes, las coordenadas permanecen iguales
            - Las nuevas imágenes se guardan con sufijos descriptivos
            - Primero debes validar un dataset en la pestaña anterior
            """)

            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### Transformaciones Geométricas:")

                    flip_h_checkbox = gr.Checkbox(
                        label="🔄 Volteo Horizontal",
                        value=False,
                        info="Espeja la imagen de izquierda a derecha"
                    )

                    flip_v_checkbox = gr.Checkbox(
                        label="🔃 Volteo Vertical",
                        value=False,
                        info="Espeja la imagen de arriba a abajo"
                    )

                    flip_both_checkbox = gr.Checkbox(
                        label="🔄🔃 Volteo Horizontal y Vertical",
                        value=False,
                        info="Espeja la imagen en ambas direcciones (rotación 180°)"
                    )

                    gr.Markdown("---")
                    gr.Markdown("#### Ajustes de Brillo:")

                    brighten_slider = gr.Slider(
                        minimum=0,
                        maximum=100,
                        step=5,
                        value=0,
                        label="☀️ Aumentar Brillo (%)",
                        info="0 = sin cambios, 100 = brillo máximo"
                    )

                    darken_slider = gr.Slider(
                        minimum=0,
                        maximum=100,
                        step=5,
                        value=0,
                        label="🌙 Reducir Brillo (%)",
                        info="0 = sin cambios, 100 = imagen negra"
                    )

                    augment_btn = gr.Button(
                        f"✨ {t('augment_button')}",
                        variant="primary",
                        size="lg"
                    )

                with gr.Column():
                    gr.Markdown("#### Vista Previa de las Transformaciones:")
                    gr.Markdown("""
                    **Volteo Horizontal:**
                    - Coordenadas X: `nuevo_x = 1.0 - viejo_x`
                    - Coordenadas Y: sin cambios
                    - Sufijo: `_flip_h`

                    **Volteo Vertical:**
                    - Coordenadas X: sin cambios
                    - Coordenadas Y: `nuevo_y = 1.0 - viejo_y`
                    - Sufijo: `_flip_v`

                    **Volteo Ambos:**
                    - Coordenadas X: `nuevo_x = 1.0 - viejo_x`
                    - Coordenadas Y: `nuevo_y = 1.0 - viejo_y`
                    - Sufijo: `_flip_both`

                    **Ajustes de Brillo:**
                    - Coordenadas: sin cambios
                    - Píxeles: multiplicados por factor de brillo
                    - Sufijo: `_bright{X}` o `_dark{X}`

                    Todas las coordenadas están normalizadas (0-1)
                    """)

            augmentation_output = gr.Textbox(
                label="Resultado de Augmentation",
                lines=15
            )

            augment_btn.click(
                fn=apply_augmentation_ui,
                inputs=[flip_h_checkbox, flip_v_checkbox, flip_both_checkbox,
                        brighten_slider, darken_slider],
                outputs=[augmentation_output]
            )

            gr.Markdown("---")
            gr.Markdown("### 📥 Descargar Dataset Aumentado")
            gr.Markdown("""
            Descarga el dataset completo (imágenes originales + aumentadas + anotaciones) en formato ZIP.

            **Nota:** El ZIP incluirá todas las imágenes y anotaciones del dataset actual,
            incluyendo las generadas por data augmentation.
            """)

            with gr.Row():
                download_dataset_btn = gr.Button(
                    "📦 Preparar Dataset para Descarga",
                    variant="secondary",
                    size="lg"
                )

            download_status = gr.Textbox(
                label="Estado de la Descarga",
                lines=10,
                interactive=False
            )

            dataset_zip_output = gr.File(
                label="📥 Descargar Dataset ZIP",
                interactive=False
            )

            download_dataset_btn.click(
                fn=download_augmented_dataset,
                inputs=[],
                outputs=[dataset_zip_output, download_status]
            )

        # ====================================================================
        # TAB 3: TRAINING
        # ====================================================================

        with gr.Tab(f"🚀 {t('training_tab')}"):
            gr.Markdown("### Configuración de Entrenamiento")
            gr.Markdown("""
            ⚠️ **Nota sobre Batch Size y memoria GPU:**
            - **GPU con 4-6 GB VRAM**: Usar batch size 4-8
            - **GPU con 8-12 GB VRAM**: Usar batch size 8-16
            - **GPU con 16+ GB VRAM**: Usar batch size 16-32
            - Si recibes error **OOM (Out of Memory)**, reduce el batch size
            """)

            with gr.Row():
                with gr.Column():
                    model_dropdown = gr.Dropdown(
                        choices=list(SUPPORTED_MODELS.keys()),
                        value='MobileNetV2_I320',
                        label=t('model_selection')
                    )
                    epochs_input = gr.Slider(5, 100, value=40, step=5, label=t('epochs_label'))
                    batch_size_input = gr.Slider(
                        1, 64, value=8, step=2,
                        label=t('batch_size_label'),
                        info="⚠️ Reduce si recibes error OOM. Valor seguro: 4-8"
                    )

                with gr.Column():
                    learning_rate_input = gr.Number(value=0.001, label="Learning Rate")

            gr.Markdown("---")
            gr.Markdown("### ⚡ Opciones de Cuantización")
            gr.Markdown("""
            Selecciona los tipos de cuantización a generar automáticamente al finalizar el entrenamiento.

            ⚠️ **Importante:** Si no cuantizas en la misma sesión que entrenar, más tarde no será posible.
            """)

            with gr.Row():
                train_float32_check = gr.Checkbox(label="Float32", value=True, info="Precisión completa")
                train_float16_check = gr.Checkbox(label="Float16", value=True, info="Balance precisión/tamaño")
                train_int8_check = gr.Checkbox(label="Int8", value=False, info="Máxima compresión (requiere más tiempo)")

            train_btn = gr.Button(f"🚀 {t('start_training')}", variant="primary", size="lg")

            training_output = gr.Code(label="Salida del Entrenamiento", lines=20, language="shell", interactive=False)

            train_btn.click(
                fn=train_model,
                inputs=[
                    dataset_path_state,
                    model_dropdown,
                    epochs_input,
                    batch_size_input,
                    learning_rate_input,
                    train_float32_check,
                    train_float16_check,
                    train_int8_check
                ],
                outputs=[training_output]
            )

        # ====================================================================
        # TAB 4: METRICS VISUALIZATION
        # ====================================================================

        with gr.Tab("📊 Métricas"):
            gr.Markdown("### Visualización Detallada de Métricas")
            gr.Markdown("Analiza el rendimiento del modelo entrenado con gráficos y tablas detalladas")

            with gr.Row():
                with gr.Column(scale=3):
                    # Selector de modelo para métricas
                    metrics_model_selection = gr.Dropdown(
                        choices=["Cargando modelos..."],
                        label="Seleccionar Modelo",
                        info="Elige un modelo guardado para ver sus métricas",
                        interactive=True
                    )
                with gr.Column(scale=1):
                    refresh_metrics_models_btn = gr.Button("🔄 Actualizar Lista", size="sm")

            refresh_metrics_btn = gr.Button("📊 Mostrar Métricas", variant="primary", size="lg")

            with gr.Row():
                with gr.Column(scale=2):
                    metrics_summary = gr.Markdown("ℹ️ Selecciona un modelo y click en 'Mostrar Métricas'")

                with gr.Column(scale=1):
                    loss_plot = gr.Image(label="📉 Model Loss")

            with gr.Row():
                ap_table = gr.Image(label="📊 Average Precision (AP)")

            with gr.Row():
                ar_table = gr.Image(label="📊 Average Recall (AR)")

            # Actualizar lista de modelos
            refresh_metrics_models_btn.click(
                fn=update_model_dropdown,
                inputs=[],
                outputs=[metrics_model_selection]
            )

            # Generar visualizaciones
            refresh_metrics_btn.click(
                fn=generate_metrics_visualization,
                inputs=[metrics_model_selection],
                outputs=[loss_plot, ap_table, ar_table, metrics_summary]
            )

            # Inicializar dropdown al cargar
            app.load(
                fn=update_model_dropdown,
                inputs=[],
                outputs=[metrics_model_selection]
            )

        # ====================================================================
        # TAB 5: INFERENCE
        # ====================================================================

        with gr.Tab(f"🔮 {t('inference_tab')}"):
            gr.Markdown("### Realizar Inferencia")
            gr.Markdown("Prueba el modelo entrenado con nuevas imágenes. Puedes subir múltiples imágenes.")

            with gr.Row():
                with gr.Column(scale=1):
                    # Upload múltiple de imágenes
                    image_input = gr.File(
                        label="📤 Subir Imágenes",
                        file_count="multiple",
                        file_types=["image"],
                        type="filepath"
                    )

                    gr.Markdown("#### Selección de Modelo")

                    # Botón para refrescar lista de modelos
                    refresh_models_btn = gr.Button("🔄 Actualizar Lista de Modelos", size="sm")

                    # Dropdown para seleccionar modelo
                    model_selection = gr.Dropdown(
                        choices=["Cargando modelos..."],
                        label="Modelo Entrenado",
                        info="Selecciona un modelo previamente entrenado",
                        interactive=True
                    )

                    # Dropdown para seleccionar archivo específico del modelo
                    model_file_selection = gr.Dropdown(
                        choices=["Selecciona primero un modelo"],
                        label="Archivo del Modelo (.tflite)",
                        info="float32 (mayor precisión) o float16 (más rápido)",
                        interactive=False
                    )

                    score_threshold_input = gr.Slider(
                        0.0, 1.0, value=0.4, step=0.05,
                        label="Score Threshold",
                        info="Umbral de confianza para mostrar detecciones"
                    )

                    predict_btn = gr.Button(f"🔮 {t('predict_button')}", variant="primary", size="lg")

                with gr.Column(scale=2):
                    prediction_output = gr.Textbox(label="Resultados", lines=8)

                    # Galería de imágenes procesadas
                    inference_gallery = gr.Gallery(
                        label="Imágenes con Detecciones",
                        show_label=True,
                        columns=3,
                        rows=2,
                        height="auto",
                        object_fit="contain"
                    )

                    # Imagen seleccionada en grande
                    selected_image_display = gr.Image(
                        label="Imagen Seleccionada",
                        type="pil",
                        interactive=False
                    )

            # Estado para almacenar las imágenes procesadas
            processed_images_state = gr.State([])

            # Conectar eventos
            # Actualizar lista de modelos al cargar o al hacer click en refresh
            refresh_models_btn.click(
                fn=update_model_dropdown,
                inputs=[],
                outputs=[model_selection]
            )

            # Actualizar archivos cuando se selecciona un modelo
            model_selection.change(
                fn=update_model_files_dropdown,
                inputs=[model_selection],
                outputs=[model_file_selection]
            )

            # Realizar inferencia en múltiples imágenes
            predict_btn.click(
                fn=perform_inference_multiple,
                inputs=[image_input, model_selection, model_file_selection, score_threshold_input],
                outputs=[prediction_output, inference_gallery, processed_images_state]
            )

            # Cuando se selecciona una imagen de la galería, mostrarla en grande
            inference_gallery.select(
                fn=show_selected_image,
                inputs=[processed_images_state],
                outputs=[selected_image_display]
            )

            # Inicializar dropdown de modelos al cargar la página
            app.load(
                fn=update_model_dropdown,
                inputs=[],
                outputs=[model_selection]
            )

        # ====================================================================
        # FOOTER
        # ====================================================================

        gr.Markdown("---")
        gr.Markdown("## 🧠 Rachael Vision - Object Detection Platform")
        gr.Markdown("© 2024 Rachael Vision | MediaPipe Model Maker | v1.0")

    return app

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("🚀 Iniciando Rachael Object Detection Training App...")
    print(f"📊 TensorFlow: {tf.__version__}")
    print(f"📊 MediaPipe: {mp.__version__}")

    # Check GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✅ GPU disponible: {gpus}")
    else:
        print("⚠️ Ejecutando en modo CPU")

    # Create and launch app
    app = create_interface()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        inbrowser=False
    )
