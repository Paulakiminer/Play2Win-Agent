"""Local Windows OCR, used on result screens rather than in the real-time loop."""

from __future__ import annotations

import asyncio
import re

import cv2


class ScoreReader:
    def __init__(self):
        self.engine=None
        try:
            from winrt.windows.media.score_reader import OcrEngine
            self.engine=OcrEngine.try_create_from_user_profile_languages()
        except Exception:
            self.engine=None

    async def _read(self, frame):
        from winrt.windows.media.score_reader import OcrEngine
        from winrt.windows.graphics.imaging import BitmapDecoder
        from winrt.windows.attempt_database.streams import InMemoryRandomAccessStream, DataWriter
        ok,encoded=cv2.imencode(".png",frame)
        if not ok:
            return ""
        stream=InMemoryRandomAccessStream()
        writer=DataWriter(stream)
        writer.write_bytes(bytearray(encoded.tobytes()))
        await writer.store_async(); await writer.flush_async(); stream.seek(0)
        decoder=await BitmapDecoder.create_async(stream)
        bitmap=await decoder.get_software_bitmap_async()
        engine=self.engine or OcrEngine.try_create_from_user_profile_languages()
        if engine is None:
            return ""
        result=await engine.recognize_async(bitmap)
        return result.text

    def read_text(self,frame) -> str:
        try:
            return asyncio.run(self._read(frame))
        except Exception:
            return ""

    def read_ranked_candidate(self, frame) -> tuple[int | None, str, str]:
        """Return only a score tied to the Ranked result-card score field.

        The previous fallback accepted nearest seven-segment matches and any
        number in the HUD. Those guesses can turn a 1 into 7 or pick a level
        number. Ranked totals now prefer OCR beside the SCORE heading, then
        accept only exact glyph matches in the fixed result-score region.
        """
        h,w=frame.shape[:2]
        band=frame[int(h*.185):int(h*.305),int(w*.25):int(w*.75)]
        text=""
        label_score=None
        band_only_num=None
        if band.size:
            enlarged=cv2.resize(band,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
            text=self.read_text(enlarged)
            match=re.search(r"\bSCORE\b\s*[:\-]?\s*([\d, ]{1,12})",text,re.IGNORECASE)
            label_score=self._parse_grouped_score(match.group(1)) if match else None
            if label_score is None:
                band_nums=re.findall(r"\b(\d{1,7})\b",text.replace(",",""))
                if len(band_nums)==1:
                    band_only_num=int(band_nums[0])
        score=self._read_result_glyphs(frame,exact=True)
        cnn_score=None; cnn_confidence=0.0
        try:
            from .score_digit_recognition import predict_manual_model
            prediction=predict_manual_model(frame)
            if prediction and prediction[1]>=0.985:
                cnn_score,cnn_confidence,_=prediction
        except Exception:
            # CNN OCR is an optional, local enhancement. Existing independent
            # Windows OCR and exact-glyph paths remain available if it fails.
            pass
        full_text=self.read_text(frame)
        # No +points reading is taken from the whole screen: the card also
        # prints "+1 to pass the next one" and the ad/box rewards, so a
        # full-frame match can be a bonus line rather than the run score.
        # Only the tightly bounded run-points crop below is trusted.
        gain_score=None
        # The result card repeats the run points beside the bottom progress
        # bar. Full-screen OCR often skips this small line, so read a tightly
        # bounded crop as an independent cross-check for ambiguous 1/7 glyphs.
        gain_crop=frame[int(h*.80):int(h*.91),int(w*.34):int(w*.74)]
        gain_text=""
        if gain_crop.size:
            for scale in (3,5):
                enlarged=cv2.resize(gain_crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
                candidate_text=self.read_text(enlarged)
                gain_text+=candidate_text+" "
                matches=re.findall(r"\+\s*(\d{1,7})\b",candidate_text.replace(",",""))
                if matches:
                    crop_gain=int(matches[-1])
                    if gain_score is not None and gain_score!=crop_gain:
                        return None,"score_fields_disagree",f"full_gain={gain_score}; crop_gain={crop_gain}; full={full_text}; crop={gain_text}"
                    gain_score=crop_gain
                    break
        if label_score is None and band_only_num is not None and gain_score is not None and band_only_num==gain_score:
            label_score=band_only_num
        independent_candidates=[value for value in (label_score,score) if value is not None]
        # A CNN trained from human corrections is used as an independent
        # consistency check, but never verifies a score by itself. Confidence
        # values were overconfident on one held-out 0/4 confusion, so keeping
        # this guard protects Ranked totals from a learned-model-only guess.
        if cnn_score is not None and independent_candidates and cnn_score not in independent_candidates:
            return None,"score_fields_disagree",f"independent={independent_candidates}; manual_cnn={cnn_score} ({cnn_confidence:.4f}); full={full_text}"
        candidates=independent_candidates
        if candidates and len(set(candidates))!=1:
            return None,"score_fields_disagree",f"band={text}; full={full_text}"
        if candidates and gain_score is not None and gain_score!=candidates[0]:
            return None,"score_fields_disagree",f"score={candidates[0]}; gain={gain_score}; full={full_text}; crop={gain_text}"
        if candidates:
            value=candidates[0]
            # The custom font renders 1 and 7 with the same seven-segment
            # mask. Never count either digit from shape alone: require the
            # independently rendered +points line or SCORE text to agree.
            if any(digit in str(value) for digit in "17") and label_score!=value and gain_score!=value and cnn_score!=value:
                return None,"ambiguous_one_seven",f"top={value}; label={label_score}; gain={gain_score}; full={full_text}; crop={gain_text}"
            evidence=[]
            if label_score==value:
                evidence.append("score_label_ocr")
            if score==value:
                evidence.append("exact_score_glyphs")
            if cnn_score==value:
                evidence.append("manual_cnn")
            if gain_score==value:
                evidence.append("gain_ocr")
            source="+".join(evidence) or "unverified_reader"
            return value,source,f"band={text}; full={full_text}; gain={gain_text}; cnn_confidence={cnn_confidence:.4f}"
        return None,"unreadable",f"band={text}; full={full_text}; gain={gain_text}"

    @staticmethod
    def _parse_grouped_score(token: str) -> int | None:
        """Parse OCR score text with valid optional thousands separators."""
        token=re.sub(r"\s+","",str(token))
        if not token:
            return None
        if "," in token:
            groups=token.split(",")
            if not (1<=len(groups[0])<=3 and groups[0].isdigit() and
                    all(len(group)==3 and group.isdigit() for group in groups[1:])):
                return None
            digits="".join(groups)
        else:
            digits=token
        if not digits.isdigit() or not 1<=len(digits)<=7:
            return None
        return int(digits)

    @staticmethod
    def verification_evidence(source: str, score: int) -> tuple[str, ...]:
        """Return independent agreeing score fields sufficient for auto-verification.

        A single OCR pass can provide a useful review suggestion, but cannot
        promote a score into the trusted ledger. Scores containing 1 or 4 need
        one of the separately printed text fields because those digits have
        caused known glyph confusion in this font.
        """
        source = str(source or "")
        evidence = tuple(name for name in (
            "score_label_ocr", "exact_score_glyphs", "manual_cnn", "gain_ocr"
        ) if name in source)
        if len(evidence) < 2:
            return ()
        if any(digit in str(int(score)) for digit in "14") and not any(
                name in evidence for name in ("score_label_ocr", "gain_ocr")):
            return ()
        return evidence

    def read_score(self,frame) -> tuple[int | None,str]:
        text=self.read_text(frame)
        norm=text.replace(",","").replace("：",":")
        match=re.search(r"\bSCORE\b\s*[:\-]?\s*(\d{1,9})",norm,re.IGNORECASE)
        if match:
            return int(match.group(1)),text
        # The Ranked result card uses a segmented display font that Windows OCR
        # often skips. Read its large, tightly positioned score glyphs locally.
        score=self._read_result_glyphs(frame)
        if score is not None:
            return score,text+" | local segmented score"
        # Practice's result card places the run score before the separate personal-best line.
        match=re.search(r"\bSCORE\b[\s\S]{0,50}?\b(\d{1,9})\b",norm,re.IGNORECASE)
        if match:
            return int(match.group(1)),text
        # Practice mode shows the run total beside its icon in the upper-left
        # HUD, while the result card may omit the word SCORE from OCR.
        h,w=frame.shape[:2]
        crop=frame[int(h*.055):int(h*.19),int(w*.07):int(w*.31)]
        if crop.size:
            crop=cv2.resize(crop,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
            digits=self.read_text(crop)
            nums=re.findall(r"\b(\d{1,8})\b",digits.replace(",",""))
            if nums:
                return int(nums[0]),text+" | HUD:"+digits
        # Windows OCR misses the game's custom outlined zero glyph. On its
        # result card, SCORE sits directly above one centered, square glyph.
        # Recognize that shape only in that tightly bounded result-score ROI.
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        roi=gray[int(h*.31):int(h*.38),int(w*.35):int(w*.65)]
        binary=cv2.threshold(roi,85,255,cv2.THRESH_BINARY)[1]
        n,_,stats,_=cv2.connectedComponentsWithStats(binary)
        for i in range(1,n):
            _,_,bw,bh,area=stats[i]
            ratio=bw/max(1,bh)
            if w*.045<=bw<=w*.13 and .80<=ratio<=1.20 and area>=h*w*.001:
                return 0,text+" | score-glyph:zero"
        return None,text

    @staticmethod
    def _read_result_glyphs(frame, exact: bool = False) -> int | None:
        h,w=frame.shape[:2]
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        y0,y1=int(h*.22),int(h*.30)
        x0,x1=int(w*.15),int(w*.85)
        roi=gray[y0:y1,x0:x1]
        patterns={
            "0":(1,1,1,0,1,1,1), "1":(0,0,1,0,0,1,0),
            "2":(1,0,1,1,1,0,1), "3":(1,0,1,1,0,1,1),
            "4":(0,1,1,1,0,1,0), "5":(1,1,0,1,0,1,1),
            "6":(1,1,0,1,1,1,1), "7":(1,0,1,0,0,1,0),
            "8":(1,1,1,1,1,1,1), "9":(1,1,1,1,0,1,1),
        }
        for threshold in (180,140,110,80):
            binary=cv2.threshold(roi,threshold,255,cv2.THRESH_BINARY)[1]
            count,_,stats,_=cv2.connectedComponentsWithStats(binary)
            glyphs=[]
            for i in range(1,count):
                x,y,bw,bh,area=map(int,stats[i])
                if (area>=max(100,int(h*w*.00035)) and
                    .015*w<=bw<=.14*w and .032*h<=bh<=.075*h):
                    glyphs.append((x,y,bw,bh))
            glyphs.sort(key=lambda q:q[0])
            if not 1<=len(glyphs)<=8:
                continue
            digits=[]
            for x,y,bw,bh in glyphs:
                glyph=cv2.resize(binary[y:y+bh,x:x+bw],(40,50),interpolation=cv2.INTER_NEAREST)>0
                zones=(glyph[2:8,8:32],glyph[9:18,4:9],glyph[9:18,31:36],
                       glyph[22:28,8:32],glyph[32:41,4:9],glyph[32:41,31:36],
                       glyph[43:49,8:32])
                bits=tuple(int(float(zone.mean())>limit) for zone,limit in zip(zones,(.5,.85,.5,.65,.65,.5,.5)))
                digit,distance=min(((d,sum(a!=b for a,b in zip(bits,pattern)))
                                    for d,pattern in patterns.items()),key=lambda item:item[1])
                if distance>(0 if exact else 1):
                    break
                # This display font gives a 1 a small top flag, so its seven
                # segment mask can exactly resemble 7. Separate the forms by
                # the rendered glyph width; leave the middle band unclassified.
                if exact and digit=="7":
                    ratio=bw/max(1,bh)
                    if ratio<.62:
                        digit="1"
                    elif ratio<.90:
                        # The text font can render 1 and 7 with the same seven
                        # segment mask. Do not guess in the overlapping width
                        # range; an independent score field must resolve it.
                        break
                digits.append(digit)
            if len(digits)==len(glyphs):
                return int("".join(digits))
        return None
