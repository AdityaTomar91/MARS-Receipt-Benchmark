"""Optional pilot. Display one private document at a time. No participant identifiers."""
from pathlib import Path
import csv
import random
import time
from zipfile import ZipFile
from cohort import cohort,truth
from ocr import image,key

def pilot(root,count):
    import tkinter as tk
    from PIL import ImageTk
    if root.resolve().is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("Pilot log must be kept outside the repository")
    rows=cohort(root)
    ids=sorted(i for i in rows if rows[i][0]=="test")
    random.Random(42).shuffle(ids)
    with ZipFile(root/"1_Images.zip") as z,(root/"pilot.csv").open("x",newline="") as log:
        names={key(n):n for n in z.namelist()}
        out=csv.writer(log)
        out.writerow(["trial","seconds","exact","absolute_difference_cents"])
        win=tk.Tk()
        win.title("Total transcription | enter an amount, then press Return")
        answer=tk.Entry(win,font=("Arial",16))
        answer.pack()
        label=tk.Label(win)
        label.pack()
        queue=iter(enumerate(ids[:count],1))
        def advance():
            item=next(queue,None)
            if item is None:
                win.destroy()
                return
            idx,i=item
            im=image(z.read(names[i]))
            im.thumbnail((win.winfo_screenwidth()-100,win.winfo_screenheight()-160))
            label.photo=ImageTk.PhotoImage(im)
            label.configure(image=label.photo)
            win.update_idletasks()
            start=time.perf_counter()
            def accept(event):
                val=truth(answer.get().strip())
                if val is None:
                    win.bell()
                    return
                y=rows[i][2]
                out.writerow([idx,round(time.perf_counter()-start,3),int(val==y),abs(val-y)])
                log.flush()
                answer.delete(0,"end")
                advance()
            answer.bind("<Return>",accept)
            answer.focus_set()
        advance()
        win.mainloop()

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("private_directory",type=Path)
    p.add_argument("--count",type=int,default=20)
    args=p.parse_args()
    pilot(args.private_directory,args.count)
