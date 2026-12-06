"""Narrow adaptations for HAL's installed queue, broker and cooling owner."""


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Unsupported HAL source anchor: " + old.splitlines()[0])
    return source.replace(old,new,1)


def queue(source):
    source = replace(source,"import hal_bench_tuning\n",
                     "import hal_bench_tuning\nimport benchmark_fan_override as benchmark_fans\n")
    source = replace(source,"        profile=spec.get('profile')\n",
                     "        benchmark_fans.validate(spec)\n"
                     "        if 'fan_percent' in spec:common.add('fan_percent')\n"
                     "        profile=spec.get('profile')\n")
    source = replace(source,"        with (folder/'runner.log').open('w') as log:\n",
                     "        benchmark_fans.renew(spec,folder.name,write_json)\n"
                     "        with (folder/'runner.log').open('w') as log:\n")
    source = replace(source,"                    try:\n                        progress = read_json(folder/'public-progress.json')",
                     "                    benchmark_fans.renew(spec,folder.name,write_json)\n"
                     "                    try:\n                        progress = read_json(folder/'public-progress.json')")
    source = replace(source,"                    if self.active_gpu in ('r9700','both'):REAR.unlink(missing_ok=True)\n",
                     "                    benchmark_fans.release(folder.name)\n"
                     "                    if self.active_gpu in ('r9700','both'):REAR.unlink(missing_ok=True)\n")
    return source


def broker(source):
    anchor = "    if data.get('parallel',False):job['parallel']=data['parallel']\n"
    return replace(source,anchor,anchor +
                   "    if 'fan_percent' in data:job['fan_percent']=data['fan_percent']\n")


def cooling(source):
    source = replace(source,"from hal_cooling_transport import CoolingTransport\n",
                     "from hal_cooling_transport import CoolingTransport\nimport benchmark_fan_override as benchmark_fans\n")
    source = replace(source,"            with GPU_LOCK:\n                if control_protection:",
                     "            fan_lease=benchmark_fans.read()\n"
                     "            with GPU_LOCK:\n                if control_protection:")
    source = replace(source,"                    gpu.guard()\n",
                     "                    targets={} if not fan_lease else {b:fan_lease['percent'] for b in fan_lease['gpus']}\n"
                     "                    gpu.guard(targets)\n")
    source = replace(source,"                policy=decide(gpu_hot,cpu,readings,floors)\n",
                     "                case_floors=floors if not fan_lease else dict.fromkeys(floors,fan_lease['percent'])\n"
                     "                policy=decide(gpu_hot,cpu,readings,case_floors)\n"
                     "                if fan_lease:policy['benchmark_fan_percent']=fan_lease['percent']\n")
    return source


def gpu_helper(source):
    source = replace(source,"def guard():\n","def guard(benchmark_targets=None):\n    benchmark_targets = benchmark_targets or {}\n")
    source = replace(source,"            if count >= 3:\n",
                     "            benchmark_active = b in benchmark_targets\n"
                     "            if benchmark_active:\n"
                     "                percent = max(benchmark_targets[b],curve_percent(s['pkg_c'],s['vram_c']))\n"
                     "            if count >= 3:\n")
    source = replace(source,"            if (not manual_active and s['mode']==1",
                     "            if (not manual_active and not benchmark_active and not previous.get('benchmark_active') and s['mode']==1")
    source = replace(source,"            if percent != old or s['mode'] != 1",
                     "            if benchmark_active != previous.get('benchmark_active',False) or percent != old or s['mode'] != 1")
    return replace(source,"'changed':now}\n","'changed':now,'benchmark_active':benchmark_active}\n")
