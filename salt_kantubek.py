import rasterio
import numpy as np
import cv2
import os
from glob import glob
import re
import matplotlib.pyplot as plt
from datetime import datetime

# === KONFIGURACJA ===
input_folder = 'C:/Users/macch/Desktop/Python_Matlab_Prog/Projekt_ARAL/Kantubek'
output_video = 'si_salinity_timelapse_Kantubek.mp4'
output_plot = 'salinity_area_change_plot_Kantubek.png' 
# Używamy trzech pasm do klasyfikacji (Green, Red, NIR)
# ZAKŁADAMY UKŁAD LANDSAT 8/9: Blue=2, Green=3, Red=4, NIR=5
green_band_index = 3 
red_band_index = 4 	
nir_band_index = 5 	
fps = 1

# === PARAMETRY KLASYFIKACJI (Dostosowane dla maksymalizacji soli) ===
WATER_THRESHOLD_NDWI = 0.05
SALINITY_THRESHOLD_SI = 0.015 

# === PARAMETRY WŁASNEJ ROZDZIELCZOŚCI ===
LANDSAT_PIXEL_SIDE_METERS = 30.0 
PIXEL_AREA_SQ_M = LANDSAT_PIXEL_SIDE_METERS * LANDSAT_PIXEL_SIDE_METERS

# === PARAMETRY MORFOLOGICZNE ===
kernel_size = 5
kernel = np.ones((kernel_size, kernel_size), np.uint8)

# Definicje kolorów (BGR dla OpenCV)
COLOR_WATER_BGR = [255, 0, 0] 	
COLOR_SALINITY_BGR = [0, 165, 255] 
COLOR_LAND_BGR = [19, 69, 139] 	

tif_files = sorted(glob(os.path.join(input_folder, '*.tif')))
frames = []
area_results = [] 

print(f"Znaleziono {len(tif_files)} plików TIFF. Rozpoczynam analizę obszaru zasolenia...")

# Słownik do mapowania angielskich nazw miesięcy na numeryczne
MONTH_MAPPING = {
    "january": "01", "february": "02", "march": "03", "april": "04",
    "may": "05", "june": "06", "july": "07", "august": "08",
    "september": "09", "october": "10", "november": "11", "december": "12"
}

# Funkcja do ekstrakcji daty z nazwy pliku
def extract_date_from_filename(filename):
    """Próbuje wyodrębnić datę z nazwy pliku w formacie YYYYMMDD lub Month_YYYY."""
    filename_lower = filename.lower()
    match_8_digit = re.search(r'(\d{8})', filename)
    if match_8_digit:
        date_str = match_8_digit.group(1)
        try:
            return datetime.strptime(date_str, '%Y%m%d').date()
        except ValueError:
            pass
    month_year_pattern = r'(' + '|'.join(MONTH_MAPPING.keys()) + r')[\s_](\d{4})'
    match_month_year = re.search(month_year_pattern, filename_lower)
    if match_month_year:
        month_name = match_month_year.group(1)
        year = match_month_year.group(2)
        month_num = MONTH_MAPPING[month_name]
        return datetime.strptime(f"{year}{month_num}01", '%Y%m%d').date()
    return None

for tif_path in tif_files:
    filename = os.path.basename(tif_path)
    current_date = extract_date_from_filename(filename)

    if current_date is None:
        print(f"Ostrzeżenie: Nie można wyodrębnić daty z pliku {filename}. Pomijanie.")
        continue

    try:
        with rasterio.open(tif_path) as src:
            
            required_bands = max(green_band_index, red_band_index, nir_band_index)
            if src.count < required_bands:
                print(f"Błąd: Plik {filename} ma tylko {src.count} kanałów. Oczekiwano kanałów do {required_bands}. Sprawdź INDEKSY PASM. Pomijanie.")
                continue

            # Wczytanie pasm dla NDWI i SI
            green = src.read(green_band_index).astype('float32')
            red = src.read(red_band_index).astype('float32')
            nir = src.read(nir_band_index).astype('float32')

            # OBLICZENIA WSKAŹNIKÓW
            np.seterr(divide='ignore', invalid='ignore')
            
            # SI = (Red - NIR) / (Red + NIR)
            denominator_si = red + nir
            salinity_index = np.divide(red - nir, denominator_si, out=np.zeros_like(red, dtype=float), where=denominator_si!=0)

            # NDWI = (Green - NIR) / (Green + NIR)
            denominator_ndwi = green + nir
            ndwi = np.divide(green - nir, denominator_ndwi, out=np.zeros_like(green, dtype=float), where=denominator_ndwi!=0)

            # KLASYFIKACJA 3-KLASOWA
            
            # Krok 1: Woda (NDWI > próg)
            water_mask = ndwi > WATER_THRESHOLD_NDWI
            
            # Krok 2: Sól (tylko na obszarze NIE-WODNYM i SI > próg)
            non_water_mask = np.logical_not(water_mask)
            salinity_raw_mask = salinity_index > SALINITY_THRESHOLD_SI
            
            final_salinity_mask = np.logical_and(non_water_mask, salinity_raw_mask)
            
            # Morfologia na masce soli
            salinity_mask_uint8 = (final_salinity_mask * 255).astype(np.uint8)
            processed_mask = cv2.morphologyEx(salinity_mask_uint8, cv2.MORPH_CLOSE, kernel)
            final_salinity_mask_processed = processed_mask == 255 # Zasolenie = True po obróbce

            # ZLICZANIE OBSZARU 
            salinity_pixel_count = np.count_nonzero(final_salinity_mask_processed)
            salinity_area_sq_m = salinity_pixel_count * PIXEL_AREA_SQ_M
            salinity_area_sq_km = salinity_area_sq_m / 1_000_000.0
            
            area_results.append((current_date, salinity_area_sq_km))

            # WIZUALIZACJA
            height, width = salinity_index.shape
            
            # Inicjalizacja maski tła na kolor LĄD (Brązowy)
            salinity_rgb = np.full((height, width, 3), COLOR_LAND_BGR, dtype=np.uint8) 

            # Nadpisanie kolorem SOLI (Pomarańczowy)
            salinity_rgb[final_salinity_mask_processed] = COLOR_SALINITY_BGR
            
            # Nadpisanie kolorem WODY (Niebieski)
            salinity_rgb[water_mask] = COLOR_WATER_BGR

            # Tekst na klatce
            text_date = current_date.strftime("%Y-%m-%d")
            # POPRAWIONO: Zmieniono 'km\u00b2' na 'km^2' dla poprawnego wyświetlania w OpenCV
            text_area = f"Obszar zasolenia: {salinity_area_sq_km:.2f} km^2" 
            
            salinity_rgb = cv2.putText(salinity_rgb, text_date, (10, 30),
                                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            salinity_rgb = cv2.putText(salinity_rgb, text_area, (10, 70),
                                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

            frames.append(salinity_rgb)

    except rasterio.RasterioIOError as e:
        print(f"Błąd odczytu pliku {filename}: {e}")
    except Exception as e:
        print(f"Wystąpił nieoczekiwany błąd podczas przetwarzania {filename}: {e}")


# ZAPIS FILMU 
if frames:
    height, width, _ = frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    for frame in frames:
        video.write(frame)

    video.release()
    print(f"\nZapisano film timelapse do: {output_video}")
else:
    print("Brak danych do utworzenia filmu. Sprawdź konfigurację folderu i ścieżki dostępu.")
    
    
# GENEROWANIE WYKRESU 
if area_results:
    area_results.sort(key=lambda x: x[0])
    dates = [result[0] for result in area_results]
    areas = [result[1] for result in area_results]

    plt.figure(figsize=(12, 6))
    plt.plot(dates, areas, marker='o', linestyle='-', color='orange') 
    
    plt.title(f'Zmiana Obszaru Zasolenia (SI > {SALINITY_THRESHOLD_SI}) w Kantubek', fontsize=16)
    # Dla Matplotlib używamy składni LaTeX ($^{2}$) dla najlepszej estetyki
    plt.ylabel(f'Obszar Zasolenia [km$^{2}$]', fontsize=12) 
    plt.xlabel('Data Obserwacji', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.gcf().autofmt_xdate()
    plt.tight_layout()
    plt.savefig(output_plot)
    plt.close()

    print(f"Zapisano wykres zmian obszaru zasolenia do: {output_plot}")
    print(f"Minimalny obszar zasolenia: {min(areas):.2f} km^2. Maksymalny obszar zasolenia: {max(areas):.2f} km^2.")