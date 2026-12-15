from rag_functions import process_document

file_path = "C://Users//Gajendra//Desktop//the-machine-native-economy.pdf"
number = process_document(file_path)

print("Number of chunks:", number)

