import rasterio
import numpy as np
import cv2
import os
from glob import glob
import re
import matplotlib.pyplot as plt
from datetime import datetime

# === KONFIGURACJA DLA OBSZARU ARAL ===
input_folder = 'C:/Users/macch/Desktop/Python_Matlab_Prog/Projekt_ARAL/Aral' # folder ze zdjęciami satelit
output_video = 'ndwi_water_timelapse_final_Aral.mp4' 
output_plot = 'water_area_change_plot_Aral.png' 
green_band_index = 3 
nir_band_index = 5
fps = 1

# === PARAMETRY KLASYFIKACJI ===
WATER_THRESHOLD_NDWI = 0.50 

# === PARAMETRY WŁASNEJ ROZDZIELCZOŚCI ===
LANDSAT_PIXEL_SIDE_METERS = 30.0 
PIXEL_AREA_SQ_M = LANDSAT_PIXEL_SIDE_METERS * LANDSAT_PIXEL_SIDE_METERS
# PIXEL_AREA_SQ_M = 900.0 m²

# === PARAMETRY MORFOLOGICZNE ===
kernel_size = 5
kernel = np.ones((kernel_size, kernel_size), np.uint8)

tif_files = sorted(glob(os.path.join(input_folder, '*.tif')))
frames = []
area_results = [] # Lista do przechowywania wyników: (data, obszar_km2)

print(f"Znaleziono {len(tif_files)} plików TIFF. Rozpoczynam analizę obszaru wody w Aral...")

# Słownik do mapowania angielskich nazw miesięcy na numeryczne (dla łatwiejszego parsowania)
MONTH_MAPPING = {
    "january": "01", "february": "02", "march": "03", "april": "04",
    "may": "05", "june": "06", "july": "07", "august": "08",
    "september": "09", "october": "10", "november": "11", "december": "12"
}

# Funkcja do ekstrakcji daty z nazwy pliku (YYYYMMDD lub słowna)
def extract_date_from_filename(filename):
    """Próbuje wyodrębnić datę z nazwy pliku w formacie YYYYMMDD lub Month_YYYY."""
    filename_lower = filename.lower()
    
    # 1. Próba parsowania formatu YYYYMMDD (jak wcześniej)
    match_8_digit = re.search(r'(\d{8})', filename)
    if match_8_digit:
        date_str = match_8_digit.group(1)
        try:
            return datetime.strptime(date_str, '%Y%m%d').date()
        except ValueError:
            pass
            
    # 2. Próba parsowania formatu 'Month_YYYY' lub 'Month YYYY'
    month_year_pattern = r'(' + '|'.join(MONTH_MAPPING.keys()) + r')[\s_](\d{4})'
    match_month_year = re.search(month_year_pattern, filename_lower)

    if match_month_year:
        month_name = match_month_year.group(1)
        year = match_month_year.group(2)
        month_num = MONTH_MAPPING[month_name]
        # Tworzymy obiekt daty, ustawiając dzień na 1. dzień miesiąca dla ujednolicenia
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
            
            # --- 1. GEOMETRIA PIKSELA ---
            # POPRAWIONO: Zmieniono 'm\u00b2' na 'm^2' w komunikacie debugowania
            print(f"DEBUG: Używana rozdzielczość piksela (Landsat): {LANDSAT_PIXEL_SIDE_METERS:.2f}m x {LANDSAT_PIXEL_SIDE_METERS:.2f}m. Obszar piksela: {PIXEL_AREA_SQ_M:.2f}m^2")
            
            if src.count < max(green_band_index, nir_band_index):
                print(f"Błąd: Plik {filename} ma tylko {src.count} kanałów. Oczekiwano kanałów {green_band_index} i {nir_band_index}. Pomijanie.")
                continue

            green = src.read(green_band_index).astype('float32')
            nir = src.read(nir_band_index).astype('float32')

            # --- OBLICZENIE NDWI ---
            np.seterr(divide='ignore', invalid='ignore')
            denominator_ndwi = green + nir
            ndwi = np.divide(green - nir, denominator_ndwi, out=np.zeros_like(green, dtype=float), where=denominator_ndwi!=0)

            # --- KLASYFIKACJA WODY I MORFOLOGIA ---
            water_mask = ndwi > WATER_THRESHOLD_NDWI
            water_mask_uint8 = (water_mask * 255).astype(np.uint8)
            processed_mask = cv2.morphologyEx(water_mask_uint8, cv2.MORPH_CLOSE, kernel)
            final_water_mask = processed_mask == 255

            # --- 2. ZLICZANIE OBSZARU ---
            water_pixel_count = np.count_nonzero(final_water_mask)
            water_area_sq_m = water_pixel_count * PIXEL_AREA_SQ_M
            
            # Konwersja na kilometry kwadratowe (1 km² = 1,000,000 m²)
            water_area_sq_km = water_area_sq_m / 1_000_000.0
            
            area_results.append((current_date, water_area_sq_km))

            # --- WIZUALIZACJA ---
            height, width = ndwi.shape
            # Tło białe (255, 255, 255)
            water_rgb = np.full((height, width, 3), 255, dtype=np.uint8) 

            # Kolor wody (BGR: Niebieski)
            COLOR_WATER = [255, 100, 0] 
            water_rgb[final_water_mask] = COLOR_WATER

            # Tekst na klatce: Nazwa pliku i obliczony obszar
            text_date = current_date.strftime("%Y-%m-%d")
            # Poprawione w poprzedniej wiadomości: Używa 'km^2'
            text_area = f"Obszar wody: {water_area_sq_km:.2f} km^2" 
            
            # Wypisanie daty
            water_rgb = cv2.putText(water_rgb, text_date, (10, 30),
                                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            # Wypisanie obszaru
            water_rgb = cv2.putText(water_rgb, text_area, (10, 70),
                                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

            frames.append(water_rgb)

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
    # Sortowanie wyników po dacie na wypadek, gdyby sortowanie plików nie było idealne
    area_results.sort(key=lambda x: x[0])
    
    dates = [result[0] for result in area_results]
    areas = [result[1] for result in area_results]

    plt.figure(figsize=(12, 6))
    plt.plot(dates, areas, marker='o', linestyle='-', color='#2F6CD9')
    
    # Tytuł wykresu odzwierciedla obszar Aral
    plt.title('Zmiana Obszaru Wody w Aral (na podstawie NDWI)', fontsize=16)
    plt.xlabel('Data Obserwacji', fontsize=12)
    # Dla Matplotlib używamy LaTeX-owego superskryptu ($^{2}$), co jest poprawne
    plt.ylabel(f'Obszar Wody [km$^{2}$]', fontsize=12) 
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Formatowanie osi X, aby daty były czytelne
    plt.gcf().autofmt_xdate()
    
    plt.tight_layout()
    plt.savefig(output_plot)
    plt.close()

    print(f"Zapisano wykres zmian obszaru wody do: {output_plot}")
    # Poprawione w poprzedniej wiadomości: Używa 'km^2'
    print(f"Minimalny obszar: {min(areas):.2f} km^2. Maksymalny obszar: {max(areas):.2f} km^2.")