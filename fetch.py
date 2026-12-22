"""Download verified public inputs into a private location."""
import hashlib
from pathlib import Path
import sys
from urllib.request import urlopen

ZEN="https://zenodo.org/records/6371710/files/"
HF="https://huggingface.co/Tanishq71/sroie-layoutlmv3/resolve/b7ddbc53b26884e32a803d7fc52525894e67102c/"
TESS="https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/por.traineddata"
FILES={
 "1_Images.zip":(ZEN+"1_Images.zip?download=1","9D734C0E41D88205521574D94D6B6E8B82B8FF73CF4D65A4CCA811A7D62826BD"),
 "2_Annotations_Json.zip":(ZEN+"2_Annotations_Json.zip?download=1","213B626DE4566B4D9776D3B038A52CBAF4BCCA55EC27460C13CA9072F94E2C51"),
 "por.traineddata":(TESS,"C4932B937207A9514B7514D518B931A99938C02A28A5A5A553F8599ED58B7DEB"),
 "lay-config.json":(HF+"config.json","B28D1E999CE87557D1549202BC73152D3C034D37C8ED7A012C31B13C35AD3D6C"),
 "lay-tokenizer.json":(HF+"tokenizer.json","5B82511C2E613D8061BF177B2E7D169E69820E11B448588E909954DCF32B2D2F"),
 "lay-processor_config.json":(HF+"processor_config.json","44727C56E03E0916D6DF36399F264BCF5A3A673BE952DB626799370DD098DAAD"),
 "lay-model.safetensors":(HF+"model.safetensors","945887FDBAAE275FF1231CE6A76E21E80853AD3424C362947B52E143338C8FFC")
}

def fetch(root):
    if root.resolve().is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("Choose a private folder outside the repository")
    root.mkdir(parents=True,exist_ok=True)
    for name,(url,expected) in FILES.items():
        path=root/name
        target=path
        if not path.exists():
            target=root/(name+".part")
            with urlopen(url,timeout=150) as response,target.open("wb") as f:
                while data:=response.read(1024*1024):
                    f.write(data)
        with target.open("rb") as f:
            actual=hashlib.file_digest(f,"sha256").hexdigest().upper()
        if actual!=expected:
            raise ValueError("Checksum mismatch for "+name)
        if target!=path:
            target.replace(path)
        print("verified",name)

if __name__=="__main__":
    fetch(Path(sys.argv[1]))
