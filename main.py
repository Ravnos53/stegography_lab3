from stego_bmp import *

def main():
    p="1"
    container_path = "brain_bmp/" + p + ".bmp"          # исходное изображение
    container_embedded = "stego/" + p + "_stego.bmp"
    container_recovered = "recovered/" + p + "_recovered.bmp"
    logo_name = "message"
    logo_recovered = logo_name + "_recovered.txt"
    logo_file = logo_name + ".txt" 
    k = 1                                 # номер битовой плоскости
    
    with open(logo_file, 'rb') as f:
        file_bytes = f.read()
    if len(file_bytes) > 32_000:
        print("Логотип больше 32 КБ!")
    bits = text_to_bits(file_bytes)

    hiding = MultiplePeakZeroPointHiding()
    test_image, _ = read_image(container_path)
    capacity = hiding.calculate_capacity(test_image)

    print(f"Размер изображения: {test_image.shape}")
    print(f"Максимальная емкость: {capacity} бит")
    print(f"Данных для встраивания: {len(bits)} бит")

    stego_image, metadata = hiding.embed_data(test_image, bits)

    save_image(stego_image, container_embedded)
    
    extracted, restored = hiding.extract_data(stego_image, metadata)
    save_image(restored, container_recovered)

    psnr=calc_psnr(container_path, container_embedded)
    print(f"PSNR stego {psnr:.2f}")
    psnr=calc_psnr(container_path, container_recovered)
    print(f"PSNR recovered {psnr:.2f}")
    # recovered_text = bits_to_text(extracted)
    # print(recovered_text)
    # hiding.visualize_histograms(test_image, stego_image)

if __name__ == "__main__":
    main()
