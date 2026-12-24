"""Calibrate control objects. Never infer a payload rating from engine defaults."""
from collections import defaultdict
import math
import sys
import json


def characterize(lines):
    probes=defaultdict(dict)
    dt=None
    settings=None
    for line in lines:
        tag,*a=line.strip().split("\t")
        if tag=="start":
            dt=float(a[0])
        if tag=="defaults":
            settings=a
        if tag=="test":
            step,i=map(int,a[:2])
            values=tuple(map(float,a[2:6]))
            if len(values)!=4 or not all(map(math.isfinite,values)) or step in probes[i]:
                raise ValueError("Invalid control sample")
            probes[i][step]=values
    if (not settings or dt!=.02 or set(probes)!=set(range(24))
            or any(set(row)!=set(range(90)) for row in probes.values())):
        raise ValueError("Incomplete physics controls")
    deceleration=[]
    for i in range(0,12,3):
        trace=probes[i]
        if (abs(trace[10][0]-2)>.001 or abs(trace[25][0])>.001 or
                abs(probes[i+1][25][0]-2)>.001 or abs(probes[i+2][35][2]-.05)>.001):
            raise ValueError("Slide, frictionless or drop control failed")
        deceleration.append((trace[10][0]-trace[15][0])/(5*dt))
    limits=[]
    for start in (12,18):
        slid=[abs(probes[start+j][59][3])>.01 for j in range(6)]
        if sorted(slid)!=slid or not any(slid) or all(slid):
            raise ValueError("No consistent breakaway interval")
        j=slid.index(True)
        limits.append([round(.8+.1*j,2),round(.9+.1*j,2)])
    return dict(player=settings[0],gravity=settings[1],defaults=settings[2],
                slide_deceleration_m_s2=[min(deceleration),max(deceleration)],
                breakaway_force_over_weight=limits,diagnostic_only=True)


if __name__=="__main__":
    print(json.dumps(characterize(open(sys.argv[1]))))