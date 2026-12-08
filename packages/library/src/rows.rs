//! Strict row decoding: every unexpected value is a [`LibraryError::Corrupt`] naming the row.

use serde::de::DeserializeOwned;
use switchy_database::{DatabaseValue, Row};

use crate::LibraryError;

/// A row of `table` identified by the integer in `key` (for error messages).
pub struct RowReader<'a> {
    table: &'static str,
    id: i64,
    row: &'a Row,
}

impl<'a> RowReader<'a> {
    /// Read the key column first so later errors carry the row id.
    pub fn new(table: &'static str, key: &'static str, row: &'a Row) -> Result<Self, LibraryError> {
        let id = int_value(row.get(key)).ok_or_else(|| LibraryError::Corrupt {
            table,
            id: None,
            column: key,
            reason: "missing or non-integer key".into(),
        })?;
        Ok(Self { table, id, row })
    }

    pub const fn id(&self) -> i64 {
        self.id
    }

    fn corrupt(&self, column: &'static str, reason: impl Into<String>) -> LibraryError {
        LibraryError::Corrupt {
            table: self.table,
            id: Some(self.id),
            column,
            reason: reason.into(),
        }
    }

    pub fn int(&self, column: &'static str) -> Result<i64, LibraryError> {
        self.opt_int(column)?
            .ok_or_else(|| self.corrupt(column, "unexpected NULL"))
    }

    pub fn opt_int(&self, column: &'static str) -> Result<Option<i64>, LibraryError> {
        match self.row.get(column) {
            None => Err(self.corrupt(column, "missing column")),
            Some(DatabaseValue::Null) => Ok(None),
            value => int_value(value)
                .map(Some)
                .ok_or_else(|| self.corrupt(column, "not an integer")),
        }
    }

    pub fn unsigned<T: TryFrom<i64>>(&self, column: &'static str) -> Result<T, LibraryError> {
        let value = self.int(column)?;
        T::try_from(value).map_err(|_| self.corrupt(column, format!("{value} out of range")))
    }

    pub fn text(&self, column: &'static str) -> Result<String, LibraryError> {
        self.opt_text(column)?
            .ok_or_else(|| self.corrupt(column, "unexpected NULL"))
    }

    pub fn opt_text(&self, column: &'static str) -> Result<Option<String>, LibraryError> {
        match self.row.get(column) {
            None => Err(self.corrupt(column, "missing column")),
            Some(DatabaseValue::Null | DatabaseValue::StringOpt(None)) => Ok(None),
            Some(DatabaseValue::String(value) | DatabaseValue::StringOpt(Some(value))) => {
                Ok(Some(value))
            }
            Some(_) => Err(self.corrupt(column, "not text")),
        }
    }

    pub fn json<T: DeserializeOwned>(&self, column: &'static str) -> Result<T, LibraryError> {
        let text = self.text(column)?;
        serde_json::from_str(&text).map_err(|error| self.corrupt(column, error.to_string()))
    }

    pub fn opt_json<T: DeserializeOwned>(
        &self,
        column: &'static str,
    ) -> Result<Option<T>, LibraryError> {
        self.opt_text(column)?
            .map(|text| {
                serde_json::from_str(&text).map_err(|error| self.corrupt(column, error.to_string()))
            })
            .transpose()
    }

    /// Decode a text column with `parse`, reporting unknown values.
    pub fn parsed<T>(
        &self,
        column: &'static str,
        parse: impl FnOnce(&str) -> Option<T>,
    ) -> Result<T, LibraryError> {
        let text = self.text(column)?;
        parse(&text).ok_or_else(|| self.corrupt(column, format!("unknown value {text:?}")))
    }
}

fn int_value(value: Option<DatabaseValue>) -> Option<i64> {
    value.and_then(|value| value.as_i64())
}
