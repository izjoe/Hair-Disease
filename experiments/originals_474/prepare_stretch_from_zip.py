"""Build data_merged/originals_v1/processed_224_stretch/{train,val,test}/<class>/ from the extracted HairDiseases_originals_v1.zip.

Same operations as the 'prep' step of experiments/originals_vgg16/pipeline2.py: EXIF transpose, RGB, PIL LANCZOS resize to 224x224
(stretch, no padding), JPEG quality 95. Existing files are not overwritten.
Usage: python prepare_stretch_from_zip.py /path/to/HairDiseases_originals_v1
"""
import csv, os, sys
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = HERE  # the pipelines read data_merged/ from this folder
OUT = f"{PROJ}/data_merged/originals_v1/processed_224_stretch"

def main(zip_root):
    S = list(csv.DictReader(open(f"{HERE}/data_merged/originals_v1/selection_originals.csv")))
    assert len(S) == 474, len(S)
    n = 0
    for r in S:
        sp, c, fn = r["split_801010"], r["class"], r["chosen_file"]
        src, dst = f"{zip_root}/{sp}/{c}/{fn}", f"{OUT}/{sp}/{c}/{fn}"
        assert os.path.exists(src), f"missing in the extracted zip: {src}"
        if os.path.exists(dst): continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.resize((224, 224), Image.LANCZOS).save(dst + ".tmp.jpg", quality=95)
        os.replace(dst + ".tmp.jpg", dst); n += 1
    print(f"{n} images written to {OUT} ({474 - n} already present)")

if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]))
