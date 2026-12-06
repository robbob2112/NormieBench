"""Adapt HAL's installed queue worker to the local benchmark profile."""


def integrate(source):
    additions = {
        "        hal_bench_tuning.validate(spec.get('tuning',{}),profile,spec.get('gpu','r9700'))":
            "        if profile == 'local-suite':\n"
            "            from hal_local_queue_profile import validate_job\n"
            "            return validate_job(spec, common)\n",
    }
    for anchor, inserted in additions.items():
        if source.count(anchor) != 1:
            raise ValueError("Unrecognized queue worker")
        if inserted not in source:
            source = source.replace(anchor, inserted + anchor)

    original = """
                    self.stop_inference(unit)
                    try:process.wait(15)"""
    replacement = """
                    if spec['profile'] != 'local-suite':
                        self.stop_inference(unit)
                    try:process.wait(15)"""
    if original in source:
        source = source.replace(original, replacement, 1)
    anchor = """
                self.stop_inference(unit)

    @staticmethod"""
    if anchor in source:
        source = source.replace(anchor, """
                if spec['profile'] != 'local-suite':
                    self.stop_inference(unit)

    @staticmethod""", 1)
    return source
