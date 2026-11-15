"""Best-effort host and NVIDIA GPU telemetry without a separate agent."""
import csv
import io
import os
import subprocess
import threading
import time
from pathlib import Path

_lock=threading.Lock();_cached_at=0.0;_cached=None;_cpu_previous=None


def _memory():
    values={}
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            key,value=line.split(':',1);values[key]=int(value.strip().split()[0])*1024
    except Exception:return None
    total=values.get('MemTotal');available=values.get('MemAvailable')
    return {'total_bytes':total,'available_bytes':available,
            'used_percent':round(100*(total-available)/total,1) if total and available is not None else None}


def _cpu_totals():
    fields=Path('/proc/stat').read_text().splitlines()[0].split()[1:]
    values=[int(x) for x in fields]
    return sum(values),values[3]+(values[4] if len(values)>4 else 0)


def _gpus():
    command=['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw',
             '--format=csv,noheader,nounits']
    try:
        result=subprocess.run(command,capture_output=True,text=True,timeout=1,check=True)
        devices=[]
        for row in csv.reader(io.StringIO(result.stdout),skipinitialspace=True):
            if len(row)<7:continue
            number=lambda value: None if value.strip().upper() in {'N/A','NA','[NOT SUPPORTED]',''} else float(value)
            devices.append({'index':int(row[0]),'name':row[1],'utilization_percent':number(row[2]),
                'memory_used_bytes':int(float(row[3])*1024**2),'memory_total_bytes':int(float(row[4])*1024**2),
                'temperature_c':number(row[5]),'power_watts':number(row[6])})
        return devices, None
    except Exception as exc:return [],repr(exc)


def collect(storage_path=None):
    storage_path = storage_path or os.environ.get('PIXIV_BENCH', str(Path.cwd()/'data'))
    global _cached_at,_cached,_cpu_previous
    now=time.monotonic()
    with _lock:
        if _cached is not None and now-_cached_at<2:return _cached
        try:load=os.getloadavg()
        except (AttributeError,OSError):load=None
        cpu_busy=None
        try:
            total,idle=_cpu_totals()
            if _cpu_previous is None:
                _cpu_previous=(total,idle);time.sleep(.1);total,idle=_cpu_totals()
            dt=total-_cpu_previous[0];di=idle-_cpu_previous[1]
            if dt>0:cpu_busy=round(100*(dt-di)/dt,1)
            _cpu_previous=(total,idle)
        except Exception:pass
        gpus,gpu_error=_gpus()
        _cached={'sampled_at_unix':time.time(),'host':{'cpu_count':os.cpu_count(),'cpu_utilization_percent':cpu_busy,
            'load_average_1_5_15':list(load) if load else None,'memory':_memory()},
            'gpus':gpus,'gpu_available':bool(gpus)}
        if gpu_error:_cached['gpu_error']=gpu_error
        _cached_at=now
        return _cached
