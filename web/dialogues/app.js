'use strict';

const $ = id => document.getElementById(id);
const key = location.hash.slice(1) || sessionStorage.getItem('access');
if (location.hash) {
  sessionStorage.setItem('access', key);
  history.replaceState(null, '', location.pathname);
}

let dialogues = [], selected = null, following = true, tag = '', rendered = '';
const clock = (ts, seconds=false) => new Date(ts*1000).toLocaleTimeString('ru-RU',
  {hour:'2-digit', minute:'2-digit', second:seconds ? '2-digit' : undefined});
const date = ts => new Date(ts*1000).toLocaleDateString('ru-RU',
  {day:'numeric', month:'long', year:'numeric'});
const now = () => Date.now()/1000;
const query = () => $('search').value.trim().toLowerCase();
const count = n => n+' '+(n%100>=11 && n%100<=14 ? 'реплик' :
  n%10===1 ? 'реплика' : n%10>=2 && n%10<=4 ? 'реплики' : 'реплик');
function make(tag, text, cls) {
  const el = document.createElement(tag);
  if (text) el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
function mark() {
  const img = make('img');
  img.src = '/mark.svg';
  img.alt = '';
  return img;
}
function highlight(el, text) {
  const q = query();
  if (!q) { el.textContent = text; return; }
  let pos = 0, index;
  const lower = text.toLowerCase();
  while ((index = lower.indexOf(q, pos)) >= 0) {
    el.append(text.slice(pos,index), make('mark',text.slice(index,index+q.length)));
    pos = index + q.length;
  }
  el.append(text.slice(pos));
}
function drawer(open) {
  $('history').classList.toggle('open', open);
  $('shade').hidden = !open;
  $('menu').setAttribute('aria-expanded', String(open));
}
function choose(id, follow) {
  selected = id;
  following = follow;
  drawer(false);
  render(true);
}
function bottom() {
  const view = $('scroll');
  return view.scrollHeight - view.clientHeight - view.scrollTop < 50;
}
function scrollEnd() {
  $('scroll').scrollTop = $('scroll').scrollHeight;
  $('down').hidden = true;
}
function list() {
  const nav = $('sessions'), frag = new DocumentFragment(), q = query();
  let label = '', shown = 0;
  const today = date(now()), yesterday = new Date();
  yesterday.setDate(yesterday.getDate()-1);
  for (const d of dialogues) {
    const first = d.messages.find(m => m.text.toLowerCase().includes(q));
    if (!first) continue;
    const start = d.messages[0].time, name = date(start);
    if (name !== label) {
      label = name;
      frag.append(make('h3', name===today ? 'Сегодня' :
        name===date(yesterday.getTime()/1000) ? 'Вчера' : name));
    }
    const button = make('button'), title = make('b');
    highlight(title, first.text.replace(/\s+/g,' '));
    const meta = make('div',null,'summary');
    meta.append(make('span',clock(start)),make('span',count(d.messages.length)));
    button.setAttribute('aria-current', String(selected===d.id));
    button.onclick = () => choose(d.id, !q && d.id===dialogues[0].id);
    button.append(title, meta);
    frag.append(button);
    shown++;
  }
  if (!shown) frag.append(make('p', q ? 'Совпадений нет' : 'Диалогов пока нет'));
  nav.replaceChildren(frag);
  $('count').textContent = shown;
}
function render(force=false) {
  if (following || !dialogues.some(d => d.id===selected))
    selected = dialogues[0]?.id || null;
  const d = dialogues.find(row => row.id===selected);
  list();
  $('latest').hidden = !d || following;
  $('codex').hidden = !d;
  const view = $('scroll'), feed = $('messages');
  if (!d) {
    rendered = '';
    $('title').textContent = 'Голосовые диалоги';
    $('subtitle').textContent = '';
    const msg = make('article',null,'empty');
    msg.append(mark(),make('p','Здесь появятся вопросы и ответы, когда Listener начнёт диалог с Codex.'));
    feed.replaceChildren(msg);
    return;
  }
  const jump = force || rendered!==d.id || bottom();
  const oldTop = view.scrollTop;
  const entries = d.messages, first = entries[0], last = entries.at(-1);
  $('title').textContent = date(first.time);
  $('subtitle').textContent = clock(first.time)+' — '+clock(last.time)+'  ·  '+count(entries.length);
  $('codex').href = 'codex://threads/'+d.id;
  const frag = new DocumentFragment();
  for (const m of entries) {
    const item = make('article',null,m.role);
    const author = make('div',null,'author');
    if (m.role==='assistant') author.append(mark());
    author.append(m.role==='user'?'Вы':'Codex',make('time',clock(m.time,true)));
    const text = make('p',null,'body');
    highlight(text,m.text);
    item.append(author,text);
    frag.append(item);
  }
  if (last.role==='user') {
    frag.append(make('div',d.pending && now()-d.pending<130 ?
      'Ожидание ответа Codex…' : 'Ответ не записан', 'wait'));
  }
  feed.replaceChildren(frag);
  rendered = d.id;
  if (force && query() && feed.querySelector('mark')) {
    feed.querySelector('mark').scrollIntoView({block:'center'});
  } else if (jump) scrollEnd();
  else view.scrollTop = oldTop;
  $('down').hidden = bottom();
}
function connection(ok, message='') {
  $('connection').classList.toggle('online',ok);
  $('state').textContent = ok ? 'Автообновление' : 'Нет связи';
  $('notice').textContent = message;
  $('notice').hidden = !message;
}
async function refresh() {
  let retry = 1000;
  try {
    const headers = {Authorization:'Bearer '+key};
    if (tag) headers['If-None-Match'] = tag;
    const response = await fetch('/api/dialogues',{headers,cache:'no-store',signal:AbortSignal.timeout(7000)});
    if (response.status===401) {
      connection(false,'Открой «Диалоги Listener» ещё раз, чтобы получить доступ.');
      return;
    }
    if (response.status===200) {
      dialogues = await response.json();
      render();
      tag = response.headers.get('ETag');
    } else if (response.status!==304) throw Error();
    const d = dialogues.find(row => row.id===selected);
    if (d?.pending && now()-d.pending>=130 && document.querySelector('.wait'))
      document.querySelector('.wait').textContent = 'Ответ не записан';
    connection(true);
    $('updated').textContent = 'Проверено '+clock(now(),true);
  } catch {
    retry = 3500;
    connection(false,'Просмотр недоступен. Если связь не восстановится, открой «Диалоги Listener» заново.');
  }
  setTimeout(refresh,retry);
}
$('search').oninput = () => {
  const q = query();
  const match = dialogues.find(d => d.messages.some(m => m.text.toLowerCase().includes(q)));
  if (match) { selected = match.id; following = !q; }
  render(true);
};
$('latest').onclick = () => { $('search').value=''; choose(dialogues[0].id,true); };
$('down').onclick = scrollEnd;
$('scroll').onscroll = () => { $('down').hidden = bottom(); };
$('menu').onclick = () => drawer(true);
$('shade').onclick = () => drawer(false);
document.addEventListener('keydown',e => { if (e.key==='Escape') drawer(false); });
matchMedia('(max-width:740px)').addEventListener('change',()=>drawer(false));
if (key) refresh();
else connection(false,'Открой страницу через «Диалоги Listener». Для просмотра нужен локальный ключ.');
