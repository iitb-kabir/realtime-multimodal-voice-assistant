"use strict";
const el = id => document.getElementById(id);
const ms = value => Math.round(value) + " ms";
let running = false, ctx, media, ws, sampler, frameTimer;
let typedTurn = -1;
let turn, speaking, quietBlocks, loudBlocks, floor, lastSpeech, awaitingReply, firstAudio;
let preroll, sources, nextSound, decodeChain, cancelTimes, previousFrame, lastFrame;
function send(type, fields) {
  if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({type, ...fields}));
}
function stopPlayback() {
  for (const source of sources) source.stop();
  sources.clear();
  nextSound = 0;
}
function microphone(pcm) {
  if (!running) return;
  const now = performance.now();
  let energy = 0;
  for (const sample of pcm) energy += (sample / 32768) ** 2;
  const rms = Math.sqrt(energy / pcm.length);
  const loud = rms > Math.max(.009, floor * 3);
  if (!loud && !speaking) floor = .97 * floor + .03 * rms;
  loudBlocks = loud ? loudBlocks + 1 : 0;
  const data = btoa(String.fromCharCode(...new Uint8Array(pcm.buffer)));
  if (!speaking) {
    preroll.push(data);
    if (preroll.length > 8) preroll.shift();
    if (loudBlocks < 2) return;
    if (awaitingReply || sources.size || nextSound > ctx.currentTime) {
      const onset = now - 40;
      cancelTimes.set(turn, onset);
      stopPlayback();
      el("local-cancel").textContent = ms(performance.now() - onset);
      send("cancel", {turn});
    }
    turn++;
    speaking = true;
    awaitingReply = false;
    firstAudio = true;
    el("response").textContent = "";
    el("status").textContent = "Listening";
    for (const block of preroll) send("audio", {turn, data:block});
    preroll = [];
  } else {
    send("audio", {turn, data});
  }
  if (loud) lastSpeech = now;
  if (loud && quietBlocks >= 2) send("resume", {turn});
  quietBlocks = loud ? 0 : quietBlocks + 1;
  if (quietBlocks === 2) { send("preview", {turn}); capture(true); }
  if (quietBlocks >= 8) {
    speaking = false;
    awaitingReply = true;
    send("end", {turn});
    el("status").textContent = "Answering";
  }
}
const canvas = document.createElement("canvas"), thumb = document.createElement("canvas");
canvas.width = 384; canvas.height = 288; thumb.width = 32; thumb.height = 24;
function capture(force = false) {
  const video = el("preview");
  if (video.readyState < 2) return;
  const small = thumb.getContext("2d", {willReadFrequently:true});
  small.drawImage(video, 0, 0, 32, 24);
  const pixels = small.getImageData(0, 0, 32, 24).data;
  let difference = 0;
  if (previousFrame) for (let i=0; i<pixels.length; i+=4) {
    for (let j=0; j<3; j++) difference += Math.abs(pixels[i+j]-previousFrame[i+j]);
  }
  const changed = force || !previousFrame || difference / (32*24*3) >= 7;
  if (!changed && performance.now()-lastFrame < 4000) return;
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  send("frame", {changed, data:canvas.toDataURL("image/jpeg", .72).split(",")[1]});
  if (changed) previousFrame = pixels;
  lastFrame = performance.now();
}
function receive(event) {
  const message = JSON.parse(event.data);
  if (message.type === "cancelled" && cancelTimes.has(message.turn)) {
    el("server-cancel").textContent = ms(performance.now()-cancelTimes.get(message.turn));
    cancelTimes.delete(message.turn);
  }
  if (message.turn !== turn || !running) return;
  if (message.type === "transcript") el("heard").textContent = message.text;
  if (message.type === "error") el("status").textContent = message.text;
  if (message.type === "text") el("response").textContent += message.text;
  if (message.type === "done") {
    awaitingReply = false;
    el("status").textContent = "Ready";
  }
  if (message.type !== "audio") return;
  if (firstAudio) {
    el("first-audio").textContent = ms(performance.now()-lastSpeech) + (turn === typedTurn ? " (from typed question)" : "");
    firstAudio = false;
  }
  const currentContext = ctx;
  decodeChain = decodeChain.then(async () => {
    const bytes = Uint8Array.from(atob(message.data), c=>c.charCodeAt(0));
    const audio = await currentContext.decodeAudioData(bytes.buffer);
    if (!running || ctx !== currentContext || message.turn !== turn) return;
    const source = ctx.createBufferSource();
    source.buffer = audio; source.connect(ctx.destination);
    nextSound = Math.max(nextSound, ctx.currentTime);
    source.start(nextSound); nextSound += audio.duration;
    sources.add(source);
    source.onended = () => sources.delete(source);
  }).catch(err => { el("status").textContent = err.message; });
}
async function stop() {
  running = false;
  el("ask-typed").disabled = true;
  clearInterval(frameTimer);
  sampler?.disconnect();
  media?.getTracks().forEach(track=>track.stop());
  if (sources) stopPlayback();
  if (ws) { ws.onclose = null; ws.close(); }
  if (ctx && ctx.state !== "closed") await ctx.close();
  el("preview").srcObject = null;
  el("toggle").textContent = "Start camera and mic";
  el("status").textContent = "Off";
}
el("toggle").onclick = async () => {
  el("toggle").disabled = true;
  try {
    if (running) { await stop(); return; }
    ctx = new AudioContext({sampleRate:16000});
    await ctx.resume();
    media = await navigator.mediaDevices.getUserMedia({video:true, audio:{echoCancellation:true, noiseSuppression:true}});
    el("preview").srcObject = media;
    await el("preview").play();
    ws = new WebSocket("ws://" + location.host + "/ws");
    await new Promise((ok, fail)=>{ ws.onopen=ok; ws.onerror=()=>fail(Error("Could not connect to the GPU service")); });
    await ctx.audioWorklet.addModule("/static/mic.js");
    sampler = new AudioWorkletNode(ctx,"microphone");
    ctx.createMediaStreamSource(media).connect(sampler);
    const silent = ctx.createGain(); silent.gain.value=0;
    sampler.connect(silent).connect(ctx.destination);
    turn=0; speaking=false; quietBlocks=0; loudBlocks=0; floor=.002; awaitingReply=false;
    preroll=[]; sources=new Set(); nextSound=0; decodeChain=Promise.resolve(); cancelTimes=new Map();
    previousFrame=null; running=true; typedTurn=-1; el("ask-typed").disabled=false;
    ws.onmessage=receive;
    ws.onclose=async()=>{ await stop(); el("status").textContent="Disconnected"; };
    sampler.port.onmessage=e=>microphone(e.data);
    capture(); frameTimer=setInterval(capture,250);
    el("toggle").textContent="Stop"; el("status").textContent="Ready";
  } catch (err) { await stop(); el("status").textContent=err.message; }
  finally { el("toggle").disabled=false; }
};

el("typed-form").onsubmit = event => {
  event.preventDefault();
  const question = el("typed").value.trim();
  if (!running || !question) return;
  send("cancel", {turn});
  stopPlayback();
  speaking = false; quietBlocks = 0; loudBlocks = 0; preroll = [];
  typedTurn = ++turn;
  firstAudio = true; awaitingReply = true; lastSpeech = performance.now();
  el("response").textContent = ""; el("heard").textContent = question;
  el("status").textContent = "Answering";
  capture(true);
  send("question", {turn, text:question});
  el("typed").value = "";
};
