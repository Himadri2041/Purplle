import cv2
import numpy as np

DARK_V_THRESHOLD = 50
DARK_RATIO_THRESHOLD = 0.7

def detect_black_uniform(frame, xyxy):
    """Return True if the upper/mid body region is predominantly dark (black uniform)."""
    try:
        x1, y1, x2, y2 = map(int, xyxy)
        x1 = max(x1, 0)
        y1 = max(y1, 0)
        x2 = min(x2, frame.shape[1])
        y2 = min(y2, frame.shape[0])

        if x2 <= x1 or y2 <= y1:
            return False

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return False

        h, w = crop.shape[:2]
        # focus upper + middle body regions (top 60% of bbox)
        end_row = max(1, int(h * 0.6))
        focus = crop[0:end_row, :]

        hsv = cv2.cvtColor(focus, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        dark_pixels = np.sum(v < DARK_V_THRESHOLD)
        total = v.size
        if total == 0:
            return False
        ratio = float(dark_pixels) / float(total)
        return ratio >= DARK_RATIO_THRESHOLD
    except Exception:
        return False


def detect_staff_uniform(store_id, frame, xyxy):
    """Return True if the person is wearing the store's staff uniform.
    Store 2 staff: Dark pink shirt (Hue 135-178, Saturation 75-255, Value 40-220) and jeans (non-pink lower body).
    Store 1 staff: Pure black (Value < 50, dark ratio >= 70%).
    """
    store_clean = str(store_id).upper()
    is_store2 = ("STORE_002" in store_clean or "ST1008" in store_clean or "1008" in store_clean)
    
    if is_store2:
        try:
            x1, y1, x2, y2 = map(int, xyxy)
            x1 = max(x1, 0)
            y1 = max(y1, 0)
            x2 = min(x2, frame.shape[1])
            y2 = min(y2, frame.shape[0])

            if x2 <= x1 or y2 <= y1:
                return False

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                return False

            h, w = crop.shape[:2]
            if h < 20 or w < 10:
                return False

            # Aspect ratio check to determine if the full body is visible
            is_full_body = (h >= 1.7 * w)

            # 1. Check upper body (y: 15% to 65%) for dark pink shirt
            y_start_up = int(h * 0.15)
            y_end_up = int(h * 0.65)
            focus_up = crop[y_start_up:y_end_up, :]
            
            hsv_up = cv2.cvtColor(focus_up, cv2.COLOR_BGR2HSV)
            
            # Saturated dark pink: H: 140-165, S: 105-255, V: 45-180 (rejects red and light pink)
            lower_dark_pink = np.array([140, 105, 45])
            upper_dark_pink = np.array([165, 255, 180])
            
            mask_up = cv2.inRange(hsv_up, lower_dark_pink, upper_dark_pink)
            pink_up_pixels = np.sum(mask_up > 0)
            total_up = hsv_up[:, :, 0].size
            if total_up == 0:
                return False
            ratio_up = float(pink_up_pixels) / float(total_up)

            if ratio_up < 0.15:
                return False
            
            # 2. Check lower body (y: 65% to 95%) to reject dresses (only for full-body crops)
            if is_full_body:
                y_start_low = int(h * 0.65)
                y_end_low = int(h * 0.95)
                focus_low = crop[y_start_low:y_end_low, :]
                
                hsv_low = cv2.cvtColor(focus_low, cv2.COLOR_BGR2HSV)
                
                # Wider pink definition (including light pink) to catch any pink dress
                lower_pink_wide = np.array([135, 40, 40])
                upper_pink_wide = np.array([178, 255, 255])
                
                mask_low = cv2.inRange(hsv_low, lower_pink_wide, upper_pink_wide)
                pink_low_pixels = np.sum(mask_low > 0)
                total_low = hsv_low[:, :, 0].size
                if total_low == 0:
                    return False
                ratio_low = float(pink_low_pixels) / float(total_low)
                
                # If the lower body is also predominantly pink, reject it as a dress
                if ratio_low >= 0.10:
                    return False
            
            return True
        except Exception:
            return False
    else:
        return detect_black_uniform(frame, xyxy)
