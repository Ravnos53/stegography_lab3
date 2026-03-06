# stego_bmp.py
from typing import Dict, List, Tuple
from collections import Counter

import numpy as np
from PIL import Image
import cv2
import matplotlib.pyplot as plt

class MultiplePeakZeroPointHiding:
    def __init__(self):
        self.used_pairs = []  # Список использованных пар (пик, ноль)
        self.embedding_map = {} 
        
    def find_peak_zero_pairs(self, histogram: Dict[int, int], num_pairs: int = 3) -> List[Tuple[int, int]]:
        intensities = sorted(histogram.keys())
        pairs = []
        
        working_hist = histogram.copy()
        
        for _ in range(num_pairs):
            if len(working_hist) < 2:
                break
                
            peak = max(working_hist.items(), key=lambda x: x[1])[0]
            
            # Ищем нулевую точку слева и справа от пика
            left_zero = None
            right_zero = None
            
            # Поиск нулевой точки слева
            for val in range(peak - 1, min(working_hist.keys()) - 1, -1):
                if val not in working_hist:
                    left_zero = val
                    break
                    
            # Поиск нулевой точки справа
            for val in range(peak + 1, max(working_hist.keys()) + 1):
                if val not in working_hist:
                    right_zero = val
                    break
            
            # Выбираем ближайшую нулевую точку
            if left_zero is not None and right_zero is not None:
                if abs(peak - left_zero) < abs(peak - right_zero):
                    zero = left_zero
                else:
                    zero = right_zero
            elif left_zero is not None:
                zero = left_zero
            elif right_zero is not None:
                zero = right_zero
            else:
                # Если нет нулевых точек, ищем ближайшую минимальную частоту
                min_freq_val = min(working_hist.items(), key=lambda x: x[1])[0]
                zero = min_freq_val
            
            pairs.append((peak, zero))
            
            # Удаляем использованную пиковую точку для поиска следующих пар
            del working_hist[peak]
            
        return pairs
    
    def shift_histogram_region(self, image: np.ndarray, peak: int, zero: int, 
                               direction: str = 'right') -> np.ndarray:
        shifted = image.copy()
        
        if direction == 'right':
            # Сдвиг вправо (peak < zero)
            if peak < zero:
                for value in range(zero - 1, peak, -1):
                    mask = (shifted == value)
                    shifted[mask] = value + 1
            # Сдвиг влево (peak > zero)
            else:
                for value in range(zero + 1, peak):
                    mask = (shifted == value)
                    shifted[mask] = value - 1
        else:  # direction == 'left'
            # Обратный сдвиг для извлечения
            if peak < zero:
                for value in range(peak + 1, zero):
                    mask = (shifted == value)
                    shifted[mask] = value - 1
            else:
                for value in range(zero, peak):
                    mask = (shifted == value)
                    shifted[mask] = value + 1
                    
        return shifted
    
    def embed_data(self, image: np.ndarray, data: List[int], 
                   num_pairs: int = 3) -> Tuple[np.ndarray, Dict]:
        if len(image.shape) != 2:
            raise ValueError("Поддерживаются только grayscale изображения")
            
        # Создаем копию изображения
        stego_image = image.copy().astype(np.int32)
        
        # Вычисляем гистограмму
        histogram = Counter(image.flatten())
        
        # Находим пары пик-ноль
        pairs = self.find_peak_zero_pairs(histogram, num_pairs)
        self.used_pairs = pairs
        
        # Сортируем пары по расстоянию между пиком и нулем
        pairs.sort(key=lambda x: abs(x[0] - x[1]), reverse=True)
        
        data_index = 0
        total_bits = len(data)
        
        print(f"Найдено пар: {len(pairs)}")
        for i, (peak, zero) in enumerate(pairs):
            if data_index >= total_bits:
                break
                
            print(f"Обработка пары {i+1}: пик={peak}, ноль={zero}")
            
            # Определяем направление сдвига
            direction = 'right' if peak < zero else 'left'
            
            # Сдвигаем гистограмму
            stego_image = self.shift_histogram_region(stego_image, peak, zero, direction)
            
            # Встраиваем данные в пиковые точки
            peak_mask = (stego_image == peak)
            peak_positions = np.where(peak_mask)
            
            bits_to_embed = min(len(peak_positions[0]), total_bits - data_index)
            self.embedding_map[f'pair_{i}'] = {
                'peak': peak,
                'zero': zero,
                'positions': [],
                'bits': []
            }
            
            for j in range(bits_to_embed):
                if data_index < total_bits:
                    row, col = peak_positions[0][j], peak_positions[1][j]
                    bit = data[data_index]
                    
                    if bit == 1:
                        if direction == 'right':
                            stego_image[row, col] = peak + 1
                        else:
                            stego_image[row, col] = peak - 1
                    # Если bit == 0, значение остается peak
                    
                    self.embedding_map[f'pair_{i}']['positions'].append((row, col))
                    self.embedding_map[f'pair_{i}']['bits'].append(bit)
                    data_index += 1
            
            print(f"  Встроено бит: {bits_to_embed}")
        
        metadata = {
            'pairs': pairs,
            'total_bits': total_bits,
            'embedded_bits': data_index,
            'image_shape': image.shape,
            'embedding_map': self.embedding_map
        }
        
        print(f"\nВсего встроено бит: {data_index} из {total_bits}")
        
        return stego_image.astype(np.uint8), metadata
    
    def extract_data(self, stego_image: np.ndarray, 
                     metadata: Dict) -> Tuple[List[int], np.ndarray]:
        restored = stego_image.copy().astype(np.int32)
        extracted_data = []
        
        pairs = metadata['pairs']
        # Обрабатываем пары в обратном порядке
        for i, (peak, zero) in enumerate(reversed(pairs)):
            pair_key = f'pair_{len(pairs)-1-i}'
            if pair_key in metadata['embedding_map']:
                pair_info = metadata['embedding_map'][pair_key]
                
                for (row, col), bit in zip(pair_info['positions'], pair_info['bits']):
                    extracted_data.append(bit)
                    
                    restored[row, col] = peak
            
            direction = 'left'
            restored = self.shift_histogram_region(restored, peak, zero, direction)
        
        return extracted_data, restored.astype(np.uint8)
    
    def calculate_capacity(self, image: np.ndarray, num_pairs: int = 3) -> int:

        histogram = Counter(image.flatten())
        pairs = self.find_peak_zero_pairs(histogram, num_pairs)
        
        total_capacity = 0
        for peak, zero in pairs:
            # Емкость равна частоте пиковой точки
            total_capacity += histogram[peak]
            
        return total_capacity
    
    def visualize_histograms(self, original: np.ndarray, 
                            stego: np.ndarray, title: str = "Гистограммы"):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Гистограмма оригинала
        axes[0].hist(original.flatten(), bins=256, range=(0, 256), 
                    alpha=0.7, color='blue', edgecolor='black')
        axes[0].set_title('Оригинальное изображение')
        axes[0].set_xlabel('Яркость')
        axes[0].set_ylabel('Частота')
        
        # Отмечаем использованные пиковые точки
        for peak, zero in self.used_pairs:
            axes[0].axvline(x=peak, color='red', linestyle='--', alpha=0.5)
            axes[0].axvline(x=zero, color='green', linestyle='--', alpha=0.5)
        
        # Гистограмма стего-изображения
        axes[1].hist(stego.flatten(), bins=256, range=(0, 256),
                    alpha=0.7, color='orange', edgecolor='black')
        axes[1].set_title('Изображение со встроенными данными')
        axes[1].set_xlabel('Яркость')
        axes[1].set_ylabel('Частота')
        
        plt.suptitle(title)
        plt.tight_layout()
        plt.show()

def calc_psnr(path1, path2):
    img1 = cv2.imread(path1)
    img2 = cv2.imread(path2)
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:  # Изображения идентичны
        return float('inf')
    MAX = 255.0  # Для 8-битного изображения
    return 20 * np.log10(MAX / np.sqrt(mse))

def read_image(path):
    img = Image.open(path).convert('L') 
    return np.array(img, dtype=np.uint8), img.histogram()

def save_image(arr, path):
    Image.fromarray(arr, mode='L').save(path)


def extract_bitplane(image, k):
    # Извлекает k-ю битовую плоскость (k=1..8, где 1 — младший бит).
    # Возвращает бинарное изображение: 0 или 255.
    if not (1 <= k <= 8):
        raise ValueError("k must be in 1..8")
    bit = k - 1  # бит 0 = младший
    mask = 1 << bit
    bitplane = (image & mask) >> bit
    binary_img = (bitplane * 255).astype(np.uint8)
    return binary_img

def text_to_bits(text):
    # Преобразует строку в список битов (MSB first per byte)
    bits = []
    for byte in text:
        # byte = ord(chr)
        for i in range(7, -1, -1):  # от старшего к младшему
        # for i in range(8):
            bits.append((byte >> i) & 1)
    return bits

def bits_to_bytes(bits):
    # Конвертируем биты в байты
    bytes_data = bytearray()

    if isinstance(bits, np.ndarray):
        bits = bits.flatten().tolist()

    for i in range(0, len(bits), 8):
        if i + 7 < len(bits):
            byte = 0
            for j in range(8):
                bit_value = int(bits[i + j]) & 1
                byte |= (bit_value << (7 - j))
            bytes_data.append(byte)
    
    return bytes_data

import io
def bits_to_img(arr, path):
    # original_shape = (128,128,4) # BMW.png file dimensions
    bytes = bits_to_bytes(arr)
    img = Image.open(io.BytesIO(bytes))
    img.save(path)

def bits_to_text(bits):
    if len(bits) % 8 != 0:
        bits = bits + [0] * (8 - len(bits) % 8)
    
    bytes_list = []
    for i in range(0, len(bits), 8):
        byte_bits = bits[i:i+8]
        byte_value = 0
        # MSB first
        for bit in byte_bits:
            byte_value = (byte_value << 1) | bit
        bytes_list.append(byte_value)
    
    return bytes(bytes_list).decode('utf-8', errors='replace')