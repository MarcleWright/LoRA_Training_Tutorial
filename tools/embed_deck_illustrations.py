"""Embed the referenced illustrations so the presentation opens as one HTML file."""

import argparse
import base64
from pathlib import Path
import re


ILLUSTRATION = re.compile(r'(<img\b[^>]*\bdata-illustration="([\w-]+\.(svg|png|jpg))"[^>]*\bsrc=")[^"]*(")')
MIME_TYPES = {'svg': 'image/svg+xml', 'png': 'image/png', 'jpg': 'image/jpeg'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('deck', type=Path)
    args = parser.parse_args()
    html = args.deck.read_text(encoding='utf-8')
    asset_folder = args.deck.parent / 'asset'

    def embed(match):
        image = (asset_folder / match[2]).read_bytes()
        encoded = base64.b64encode(image).decode('ascii')
        return f'{match[1]}data:{MIME_TYPES[match[3]]};base64,{encoded}{match[4]}'

    updated, count = ILLUSTRATION.subn(embed, html)
    if not count:
        parser.error('No illustrations declared in the deck.')
    args.deck.write_text(updated, encoding='utf-8', newline='\r\n')
    print(f'Embedded {count} illustrations.')


if __name__ == '__main__':
    main()
