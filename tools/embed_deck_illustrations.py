"""Embed the referenced asset SVGs so the presentation opens as one HTML file."""

import argparse
import base64
from pathlib import Path
import re


ILLUSTRATION = re.compile(r'(<img\b[^>]*\bdata-illustration="([\w-]+\.svg)"[^>]*\bsrc=")[^"]*(")')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('deck', type=Path)
    args = parser.parse_args()
    html = args.deck.read_text(encoding='utf-8')
    asset_folder = args.deck.parent / 'asset'

    def embed(match):
        svg = (asset_folder / match[2]).read_bytes()
        encoded = base64.b64encode(svg).decode('ascii')
        return f'{match[1]}data:image/svg+xml;base64,{encoded}{match[3]}'

    updated, count = ILLUSTRATION.subn(embed, html)
    if not count:
        parser.error('No SVG illustrations declared in the deck.')
    args.deck.write_text(updated, encoding='utf-8', newline='\r\n')
    print(f'Embedded {count} SVG illustrations.')


if __name__ == '__main__':
    main()
