"""Research reports containing only available model evidence."""
class RadiologyReportGenerator:
    @staticmethod
    def generate_report(result, filename="study.dcm", dicom_meta=None):
        meta=dicom_meta or {}
        detections=result.get("detections",[])
        alert=bool(result.get("is_broken"))
        findings=["AI fracture alert." if alert else "No AI fracture alert at the configured operating setting."]
        probability=result.get('fracture_probability')
        if isinstance(probability,(int,float)):
            label='Calibrated fracture probability' if result.get('calibration_status')=='fitted' else 'Uncalibrated fracture model score'
            findings.append(f'{label}: {probability:.3f}.')
        threshold=result.get('decision_threshold')
        if result.get('calibration_status')=='fitted' and isinstance(threshold,(int,float)):
            findings.append(f'Recorded operating threshold: {threshold:.3f}.')
        if alert and not detections: findings.append("The image-level alert has no detector localization.")
        for i,d in enumerate(detections,1):
            b=d["box"];label=f"Region {i}: {d['source']}, box {b}, detector score {d['confidence']:.3f}."
            spacing=meta.get("pixel_spacing_mm")
            if spacing and meta.get("spacing_kind")=="patient":
                label+=f" ROI extent {(b[2]-b[0])*spacing[1]:.1f} mm × {(b[3]-b[1])*spacing[0]:.1f} mm (image-plane calibration)."
            elif spacing: label+=" Detector-plane spacing is available; patient dimensions are not established."
            label+=" Learned mask available." if d.get("segmentation_source")=="yolov8s_seg_neural" else " No learned segmentation mask."
            findings.append(label)
        findings.append("No fracture subtype, fragment count or cortical continuity is established by this report.")
        finding_text="\n".join(findings)
        impression="AI FRACTURE ALERT" if alert else "NO AI FRACTURE ALERT"
        warning="Research prototype. Human review is required. A negative AI result does not exclude a fracture."
        markdown=f"# BoneScan AI research report\n\nSource: {filename}\nModel bundle: {result.get('model_bundle_id','unknown')}\nCalibration: {result.get('calibration_status','uncalibrated')}\n\n## Model findings\n{finding_text}\n\n## Assessment\n{impression}\n\n{warning}"
        return {"markdown":markdown,"findings":finding_text,"impression":impression,"triage_level":"RESEARCH REVIEW","patient_id":meta.get("patient_id","ANON"),"study_date":meta.get("study_date",""),"modality":meta.get("modality","Unspecified")}
