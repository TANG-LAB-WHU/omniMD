//! A native model as its file has it.
//!
//! The formats with a net for every type or pair of types are a [`Model`].
//! The file of a dpa1 model has shared nets and is a [`Dpa1Model`], which the
//! evaluators fold into a [`Model`]. What trains a model and writes it again
//! needs the one the file has: folded, the shared nets are gone.
use crate::{dpa1::Dpa1Model, Model, DPA1_FORMAT};
use omnimd_ml_contract::{Error, Result};

#[derive(Clone, Debug, PartialEq)]
pub enum NativeModel {
    /// Every format but `omnimd-native-dpa1`.
    PerType(Model),
    /// The shared nets, not folded.
    Dpa1(Dpa1Model),
}

impl NativeModel {
    /// The model as the text says it, which need not be a valid one.
    pub(crate) fn parse(json: &str) -> Result<Self> {
        let model = match is_dpa1(json) {
            true => serde_json::from_str(json).map(Self::Dpa1),
            false => serde_json::from_str(json).map(Self::PerType),
        };
        model.map_err(|e| Error(format!("native model JSON: {e}")))
    }

    /// Reads the file of any native model and checks it as the evaluators do.
    pub fn from_json(json: &str) -> Result<Self> {
        let model = Self::parse(json)?;
        model.validate()?;
        Ok(model)
    }

    /// Fails for a model that no evaluator takes. A dpa1 model is folded for
    /// that, so its limit on the numbers of the folded nets holds here too.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::PerType(model) => model.validate().map(drop),
            Self::Dpa1(model) => model.folded().map(drop),
        }
    }

    /// The bytes of its file.
    pub fn to_json(&self) -> Result<Vec<u8>> {
        match self {
            Self::PerType(model) => serde_json::to_vec(model),
            Self::Dpa1(model) => serde_json::to_vec(model),
        }
        .map_err(|e| Error(format!("write native model: {e}")))
    }

    /// Fails unless its file, read again, is this model in every number. In
    /// memory: no file is written.
    pub fn check_file(&self) -> Result<()> {
        let bytes = self.to_json()?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| Error(format!("the file of the model is no text: {e}")))?;
        match Self::from_json(text)? == *self {
            true => Ok(()),
            false => Err(Error(
                "the file of the model, read again, is another model".into(),
            )),
        }
    }

    pub fn type_map(&self) -> &[String] {
        match self {
            Self::PerType(model) => &model.type_map,
            Self::Dpa1(model) => &model.type_map,
        }
    }
}

/// Whether the file says it is a dpa1 model. False for a text that is no
/// native model: reading it as one then says what is wrong with it.
fn is_dpa1(json: &str) -> bool {
    #[derive(serde::Deserialize)]
    struct Format {
        format: String,
    }
    serde_json::from_str::<Format>(json).is_ok_and(|model| model.format == DPA1_FORMAT)
}
