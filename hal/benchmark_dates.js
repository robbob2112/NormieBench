"use strict";

const halDateFormat = new Intl.DateTimeFormat("en-US", {
  timeZone:"America/Denver", year:"numeric", month:"2-digit", day:"2-digit",
});

function halBenchmarkDay(value) {
  if (!value) return "";
  const date = value instanceof Date ? value : new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  const parts = Object.fromEntries(halDateFormat.formatToParts(date).map(part=>[part.type,part.value]));
  return [parts.year,parts.month,parts.day].join("-");
}

function halBenchmarkDateGroups(container, items, timestamp, render, deepLink) {
  const previous = new Map(Array.from(container.children)
    .filter(child=>Object.hasOwn(child.dataset,"benchmarkDay"))
    .map(child=>[child.dataset.benchmarkDay,child.open]));
  const days = new Map();
  for (const item of items) {
    const day = halBenchmarkDay(timestamp(item));
    if (!days.has(day)) days.set(day,[]);
    days.get(day).push(item);
  }
  const today = halBenchmarkDay(new Date());
  container.replaceChildren(...Array.from(days).sort(([a],[b])=>b.localeCompare(a)).map(([day,rows])=>{
    const group = document.createElement("details");
    group.dataset.benchmarkDay = day;
    group.open = rows.includes(deepLink) || (previous.get(day) ?? day===today);
    const summary = document.createElement("summary");
    const [year,month,date] = day.split("-");
    summary.textContent = (day ? [month,date,year].join("-") : "Undated")+" ("+rows.length+")";
    group.append(summary,...render(rows));
    return group;
  }));
}
