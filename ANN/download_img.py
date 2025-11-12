from bing_image_downloader import downloader

food = ["Pizza", "Burger"]

for food in food:
    downloader.download(food, limit=100, output_dir='food_dataset', adult_filter_off=True, force_replace=False, timeout=60)