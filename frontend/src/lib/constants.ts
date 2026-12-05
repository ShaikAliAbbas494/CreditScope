/**
 * Static text and facts that do NOT come from the model. Model results, metrics and customer
 * data are never hard-coded in the frontend: they are loaded from the FastAPI backend (Phase 3).
 */

export const APP_NAME = "CreditScope";
export const APP_VERSION = "0.1.0";

/** Same wording as the backend (creditscope.api.constants.DISCLAIMER). */
export const DISCLAIMER =
  "Educational prototype trained on a public 2005 Taiwanese dataset. It is not a lending decision, " +
  "not a credit score, and not validated for any real-world use. SHAP values describe how this " +
  "model uses its inputs; they do not show causes.";

export const DATASET_CREDIT =
  "Data: Default of Credit Card Clients, UCI Machine Learning Repository (I-Cheng Yeh), CC BY 4.0, " +
  "doi:10.24432/C55S3H.";
