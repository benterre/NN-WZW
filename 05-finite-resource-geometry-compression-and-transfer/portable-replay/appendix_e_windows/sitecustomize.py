"""Load the standard-library ZIP reader and filename codec before label isolation."""
import codecs
import zipfile

codecs.lookup("cp437")
