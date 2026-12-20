import sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'tmp/pdf-tools'))
import pymupdf
from PIL import Image, ImageOps, ImageDraw
doc=pymupdf.open(root/'output/pdf/codebase-qa-explained.pdf')
thumbs=[]
for i,page in enumerate(doc):
    pix=page.get_pixmap(matrix=pymupdf.Matrix(1.3,1.3))
    path=root/f'tmp/pdfs/page-{i+1:02}.png';pix.save(path)
    im=Image.open(path).convert('RGB');im.thumbnail((298,421))
    tile=Image.new('RGB',(318,451),'#cad4dc');tile.paste(im,((318-im.width)//2,8))
    ImageDraw.Draw(tile).text((12,433),f'Page {i+1}',fill='black');thumbs.append(tile)
    print(i+1,len(page.get_text()),page.get_text()[:70].replace('\n',' | '))
for start in range(0,len(thumbs),6):
    sheet=Image.new('RGB',(318*3,451*2),'white')
    for j,im in enumerate(thumbs[start:start+6]):sheet.paste(im,((j%3)*318,(j//3)*451))
    sheet.save(root/f'tmp/pdfs/contact-{start//6+1}.png')
print('Pages:',len(doc))
