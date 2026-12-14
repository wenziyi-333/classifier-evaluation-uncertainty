"""Fetch public data; verify Fashion-MNIST against publisher MD5s."""
import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'data'
FASHION = 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/'
FILES = {
    'train-images-idx3-ubyte.gz': '8d4fb7e6c68d591d4c3dfef9ec88bf0d',
    'train-labels-idx1-ubyte.gz': '25c81989df183df01b3e8a0aad5dffbe',
    't10k-images-idx3-ubyte.gz': 'bef4ecab320f06d8554ea6380940ec79',
    't10k-labels-idx1-ubyte.gz': 'bb300cfdad3c16e7a12a480ee83cd310',
}
# UCI 350 is the authoritative source; direct UCI downloads may be unavailable.
# This public mirror contains the UCI workbook; the original source and mirror
# are both credited in README, and the workbook's SHA-256 pins the exact bytes.
CREDIT_URL = ('https://raw.githubusercontent.com/marcelortizv/'
              'default-credit-card/main/data/default%20of%20credit%20card%20clients.xls')
CREDIT_SHA256 = 'd15f1adffec9f13c38c940135c9e65cb66f329e0bc7c212d4c2cdb16c2b203d3'


def download(url, target, algorithm, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with urllib.request.urlopen(url, timeout=120) as source, target.open('wb') as sink:
            while chunk := source.read(1024 * 1024):
                sink.write(chunk)
    hasher = hashlib.new(algorithm)
    with target.open('rb') as source:
        while chunk := source.read(1024 * 1024):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    if digest != expected:
        raise ValueError(f'Data checksum mismatch for {target}: {digest}')
    print(f'OK {target.name}: {digest}', flush=True)


if __name__ == '__main__':
    for name, md5 in FILES.items():
        download(FASHION + name, ROOT / 'fashion' / name, 'md5', md5)
    download(CREDIT_URL, ROOT / 'credit' / 'default of credit card clients.xls',
             'sha256', CREDIT_SHA256)
