"""Convert genuine recorded rollouts into labelled side-by-side MP4 comparisons."""
import json
from pathlib import Path
import subprocess
from PIL import Image, ImageDraw, ImageFont, ImageSequence

def make(run, title, filename):
    source = Path('runs') / run / 'heldout'
    rows = json.loads((source/'results.json').read_text())
    font = ImageFont.truetype('DejaVuSans.ttf',22)
    small = ImageFont.truetype('DejaVuSans.ttf',18)
    with subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
                           '-s','800x388','-r','10','-i','-','-c:v','libx264','-pix_fmt','yuv420p',
                           '-movflags','+faststart',str(Path('demonstrations')/filename)],stdin=subprocess.PIPE) as proc:
        for layout in sorted({r['layout'] for r in rows}):
            trials=[r for r in rows if r['layout']==layout]
            if len(trials)!=2:
                raise ValueError('Expected a matched pair')
            clips=[]
            for row in trials:
                frames=[]
                with Image.open(source / f"{layout}_{row['target']}.gif") as im:
                    for frame in ImageSequence.Iterator(im):
                        rgb=frame.convert('RGB').resize((392,235))
                        frames.extend([rgb]*max(1,round(frame.info.get('duration',300)/100)))
                clips.append(frames)
            for t in range(max(map(len,clips))+14):
                canvas=Image.new('RGB',(800,388),'#162331')
                draw=ImageDraw.Draw(canvas)
                draw.text((12,6),title,font=font,fill='white')
                draw.text((12,42),f'MuJoCo Go2   |   Layout {layout}   |   Two independent front-camera trials',font=small,fill='#d3e2ef')
                for idx,(row,frames) in enumerate(zip(trials,clips)):
                    left=4+400*idx
                    draw.text((left+6,76),row['target'].upper()+' station',font=small,fill='white')
                    canvas.paste(frames[min(t,len(frames)-1)],(left,105))
                    if t>=len(frames)-1:
                        draw.text((left+6,350),f"{row['reason'].upper()}   ·   Error {row['final_error_m']:.3f} m",font=small,fill='white')
                proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError('Video encoding failed')
if __name__=='__main__':
    make('q1_trained','Q1  |  DreamerV3 waypoint policy','Q1_DreamerV3_Simulation.mp4')
    make('q2_spatial','Q2  |  Language-guided station inspection','Q2_VLA_Simulation.mp4')
