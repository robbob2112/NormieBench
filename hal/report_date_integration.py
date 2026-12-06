"""Add date grouping to the existing HAL AI Benchmarks views."""

ARCHIVED_LOCAL_LINKS = r"""
 for(const name of run.local_reports||[]){
  if(!/^normiebench-\d{8}T\d{6}Z-[0-9a-f]{10}\.json$/.test(name))continue;
  const link=text('a','Open local benchmark report');
  link.href=(signedInResults?'':'https://'+location.hostname+':8443')+'/llama/benchmark-results#'+name;
  box.append(link);
 }"""


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Unrecognized AI Benchmarks layout")
    return source.replace(old, new, 1)


def integrate(html, script, date_helpers):
    html = replace_once(html, '<ul id="normiebench-report-files"></ul>', '<div id="normiebench-report-files"></div>')
    html = replace_once(html, '<div class="tableScroll"><table class="fanTable"><thead><tr><th>Model</th><th>GPU</th>'
                        '<th>Engine / settings</th><th>Streams</th><th>Tokens/sec</th><th>Result</th></tr></thead>'
                        '<tbody id="trialRows"></tbody></table></div>',
                        '<div id="trialRows"></div>')
    before = """ const tbody=byId('trialRows');tbody.replaceChildren();
 for(const r of data.rows){const tr=document.createElement('tr');let value=Number.isFinite(r.rate)?r.rate.toFixed(2):'—';let result=failureReason(r)?'Failure: '+failureReason(r):r.status;if(r.trials?.length)result+=' · repeats: '+r.trials.filter(Number.isFinite).map(x=>x.toFixed(2)).join(', ');for(const v of [r.model,r.gpu,r.backend+' · '+r.settings,String(r.streams),value,result])tr.append(text('td',v));if(r.status==='failed')tr.className='failed';tbody.append(tr)}"""
    after = """ const archiveDates=new Map((data.history||[]).flatMap(run=>run.rows.map(row=>[row.id,run.recorded_at])));
 halBenchmarkDateGroups(byId('trialRows'),data.rows,r=>r.recorded_at||r.started_at||archiveDates.get(r.id),rows=>{
  const scroll=document.createElement('div');scroll.className='tableScroll';
  const table=document.createElement('table');table.className='fanTable';
  const thead=document.createElement('thead'), headings=document.createElement('tr');
  for(const label of ['Model','GPU','Engine / settings','Streams','Tokens/sec','Result'])headings.append(text('th',label));
  thead.append(headings);
  const tbody=document.createElement('tbody');
  for(const r of rows){
   const tr=document.createElement('tr'),rate=Number.isFinite(r.rate)?r.rate.toFixed(2):'—';
   let result=failureReason(r)?'Failure: '+failureReason(r):r.status;
   if(r.trials?.length)result+=' · repeats: '+r.trials.filter(Number.isFinite).map(x=>x.toFixed(2)).join(', ');
   for(const value of [r.model,r.gpu,r.backend+' · '+r.settings,String(r.streams),rate,result])tr.append(text('td',value));
   if(r.status==='failed')tr.className='failed';
   tbody.append(tr);
  }
  table.append(thead,tbody);scroll.append(table);return [scroll];
 });"""
    script = replace_once(script, before, after)
    script = replace_once(script, "Array.from(history.children)", "Array.from(history.querySelectorAll('[data-run-key]'))")
    script = replace_once(script, "  box.append(replay);\n }", "  box.append(replay);\n }"+ARCHIVED_LOCAL_LINKS)
    script = replace_once(script, " history.replaceChildren();\n for(const run of runs){", " const boxes=new Map();\n for(const run of runs){")
    script = replace_once(script, "}history.append(box);\n }\n historySignature=signature;",
                          "}boxes.set(run,box);\n }\n"
                          " halBenchmarkDateGroups(history,runs,run=>run.recorded_at,group=>group.map(run=>boxes.get(run)));\n"
                          " historySignature=signature;")
    return html, date_helpers.rstrip() + "\n\n" + script


def authenticated_report_redirect(server, base_url):
    anchor = "    def do_GET(self):\n        url=urllib.parse.urlsplit(self.path)\n"
    handler = (
        "        if url.path == '/llama/benchmark-results':\n"
        "            self.send_response(307)\n"
        f"            self.send_header('Location', {base_url + '/llama/benchmark-results'!r})\n"
        "            self.send_header('Content-Length', '0')\n"
        "            self.end_headers()\n"
        "            return\n"
    )
    if handler in server:
        return server
    return replace_once(server, anchor, anchor + handler)
