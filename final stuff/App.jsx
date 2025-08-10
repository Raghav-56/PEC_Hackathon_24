import React, { useState } from 'react';
import './App.css';
import Center from './components/Center'; // Import the center section
import Navbar from './components/Navbar'; // Your existing Navbar component
import axios from 'axios';

function App() {
  const [pdfFile, setPdfFile] = useState(null);
  const [query, setQuery] = useState('');
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);

  // Handle file selection
  const handleFileChange = (e) => {
    setPdfFile(e.target.files[0]);
  };

  // Handle file upload
  const handleUpload = async () => {
    if (!pdfFile) {
      alert('Please upload a PDF file');
      return;
    }

    const formData = new FormData();
    formData.append('pdf', pdfFile);

    try {
      setLoading(true);
      const response = await axios.post('http://localhost:5000/upload', formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });
      alert('PDF uploaded and embeddings generated successfully.');
    } catch (error) {
      console.error('Error uploading PDF:', error);
      alert('Error uploading PDF.');
    } finally {
      setLoading(false);
    }
  };

  // Handle query submission
  const handleQuery = async () => {
    if (!query) {
      alert('Please enter a query.');
      return;
    }

    try {
      setLoading(true);
      const response = await axios.post('http://localhost:5000/query', { query });
      setResults(response.data.results);  // Assume backend returns query results
    } catch (error) {
      console.error('Error querying PDF data:', error);
      alert('Error querying the document.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="App">
      {/* Navbar */}
      <Navbar />

      {/* Center Section */}
      <Center />

      {/* Upload Section Below the Title */}
      <div className="upload-section">
        <div>
          <h2>Upload PDF</h2>
          <input type="file" accept="application/pdf" onChange={handleFileChange} />
          <button onClick={handleUpload} disabled={loading}>
            {loading ? 'Uploading...' : 'Upload PDF'}
          </button>
        </div>
      </div>

      {/* Query Input Section */}
      <div>
        <h2>Ask a Question</h2>
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Enter your query..."
        />
        <button onClick={handleQuery} disabled={loading}>
          {loading ? 'Querying...' : 'Submit Query'}
        </button>
      </div>

      {/* Results Display Section */}
      {results.length > 0 && (
        <div>
          <h2>Results</h2>
          <ul>
            {results.map((result, index) => (
              <li key={index}>
                <p>{result.text}</p>
                <small>Citation: {result.citation}</small>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export default App;
