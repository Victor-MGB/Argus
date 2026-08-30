# Sorveo CEO Chat — Prep Notes

**Meeting:** with Iso Bassey (Sorveo CEO) · booked via his leadconnector link
**Date:** Sun 30 Aug 2026 · target before 5 PM

---

## 1. Recap of the LinkedIn exchange

- Victor found Sorveo (Lagos-based AI video intelligence), messaged Iso about Argus.
- Iso viewed the repo/product, replied it was **impressive**.
- Iso asked about background/experience and what Argus does.
- Suggestion was made to line up a short call; Iso replied **"Sure let's have a chat"** and sent the booking link (leadconnector).
- Meeting is *not yet booked* — this is the first open item.

**What this means for you:** Iso is already positively inclined (said "impressive", agreed to a call). This is a warm intro, not a cold pitch. The call's job is to convert goodwill into a concrete next step (pilot / test-feature / collaboration frame).

---

## 2. What Sorveo sells (position yourself against this)

"AI video intelligence engineered for Nigerian realities":
- Works with **existing CCTV cameras** (no rip-and-replace)
- **Edge / on-prem** processing (video stays on site → NDPR compliance)
- Behaviour detection: **loitering, perimeter protection, tailgating**
- **Footfall / occupancy** analytics for retail/estates
- **Multi-channel alerts** (email, SMS, WhatsApp, app)
- **Camera health monitoring**

**Argus counterpart today** (be accurate, do not overclaim):

| Sorveo capability | Argus status |
|---|---|
| Works with existing feeds | ✅ RTSP / webcam / file upload |
| On-prem / NDPR-friendly | ✅ runs fully offline, single box |
| Loitering detection | ✅ behaviour analytics (zones + dwell threshold) |
| Footfall / occupancy | ✅ line-crossing counters + occupancy |
| Perimeter protection | 🟡 zones + crossing lines approximate it; no dedicated rule |
| Tailgating | ❌ roadmap |
| Multi-channel alerts | ❌ dashboard notifications only (no email/SMS/WhatsApp) |
| Camera health | ✅ health tab, per-model latency, per-camera up/down |
| Face recognition watchlist | ✅ ArcFace — **our differentiator, Sorveo likely lacks it** |

---

## 3. Most likely questions (predictions)

### Opening / warm-up
1. "Walk me through Argus — what does it actually do?"
2. "How long have you been building this? Just you, or a team?"
3. "How many cameras/estates is it currently running on? Any real deployments?"

### Product / technical
4. "What happens when someone loiters? What does the operator actually see?"
5. "Can it work on the CCTV cameras my clients already have?"
6. "Where does the video go? Cloud or on-premise?"
7. "How fast is it? Can it handle a whole estate?" ← **the hard one**
8. "Does it detect a person entering two doors at once (tailgating)?"
9. "How accurate is the face recognition on African faces and darker skin?"
10. "What models are you using? Why those?"

### Business / commercial
11. "How would we work together? What are you proposing?"
12. "Where's the revenue coming from — product license, per-camera, services?"
13. "Are you open to doing a proof-of-concept at a Sorveo client site?"
14. "What's your timeline and capacity? Full-time, part-time?"
15. "How should we do the demo — can I spin it up myself?"

---

## 4. Suggested responses (tight, honest)

**Q7 — Performance (the question you must nail)**
> "This laptop is pure CPU — YOLOv8n takes ~10–14s a frame here, so it's not a fair demo of throughput. The architecture is per-camera parallel: each camera gets its own pipeline, so you scale by adding edge devices (Jetson/Xavier-class) or a GPU box running 10–20 FPS per camera. I'm happy to run a GPU benchmark next to give you real per-camera numbers."

**Q9 — Face accuracy on African faces / darker skin**
> Strong true story: good African Face Recognition data matters; Argus uses ArcFace and can tune distance thresholds per client. Offer a quick live test with your own photos. This is a credibility win in the Nigerian market.

**Q6 — Where does video go**
> "Everything runs on-prem — models and video stay on the client's machine. No cloud calls at inference. That's the NDPR story: data stays in-country, on-site."

**Q11 — How we'd work**
> Propose a pilot, not a partnership. "A 2-week pilot on one site with 2–4 cameras on an edge box — free for the trial, then a per-camera licence. I'll provide the engine, you provide the client relationship and the cameras already installed." Frame Argus as the intelligence layer *under* Sorveo's product.

**Q13 — POC**
> Be careful here: you need a deployment that doesn't blow up on CPU. Only accept a POC if it's on a machine with a GPU (even a small one) or at low FPS with a few cameras. Say this upfront so the POC doesn't fail on throughput.

---

## 5. Demo script (3 minutes)

1. Open `http://localhost:8000` — **Live** tab: bounding boxes with stable `#track_id`, zone box + crossing line drawn on the video.
2. **Behaviour** tab → "Load Default Zones/Line" → occupancy and footfall-in/out rising as people cross the door line; recent loitering/crossing events listed.
3. **Bell icon** (top-right) → loitering + unknown-face notifications, unread badge, mark-as-read.
4. One-liner on NDPR: "nothing leaves this machine."

Also have ready:
- A short video of a crowd/people walking (better footfall demo than test_traffic) — record `test_people.mp4` output or bring a second clip.
- Enroll *your own* face on the spot, then show the watchlist match live — memorable, and answers Q9.

---

## 6. Questions YOU should ask him (shows you're thinking business, not just code)

1. "Who are your typical clients today — estates, banks, retail, government?"
2. "On your current installations, are the cameras already IP/RTSP-capable?"
3. "What does your current stack NOT do that clients keep asking for?" ← the gold question
4. "How do you currently price per camera, and does edge hardware sit with you or the client?"
5. "What would a successful pilot look like to you — what metric or demo wins you over?"

---

## 7. Open items before the call

- [ ] **Book the meeting** via Iso's leadconnector link (the booking link already sent)
- [ ] Pick your demo video (ideally footage with people walking, not just traffic)
- [ ] Decide your answer to "statue of deployments" — be honest; if zero real deployments, say "runs on camera feeds I control in testing; that's exactly what a pilot is for"
- [ ] Decide pricing stance *before* he asks: e.g. per-camera/month licence vs flat product fee
- [ ] Have the repo URL ready to share on the call: `https://github.com/Victor-MGB/Argus`

---

## 8. Traps to avoid

- ❌ Don't claim email/SMS/WhatsApp alerts exist — Argus is dashboard-bell only. Frame as roadmap.
- ❌ Don't show the CPU demo at full FPS and let it hang — narrate *why* it's slow before clicking play.
- ❌ Don't say "I can build anything" — anchor to what's demoed + a short roadmap.
- ❌ Don't undersell the differentiator: face watchlist matching on-prem is not something most Nigerian CCTV vendors have.
- ✅ Close the call with ONE clear next step (e.g., "I'll send a GPU throughput benchmark and a one-page pilot proposal within the week") and a date for a follow-up.